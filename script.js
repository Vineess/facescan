const video = document.getElementById('video');
const overlay = document.getElementById('overlay');

const btnStart  = document.getElementById('btnStart');
const btnEnroll = document.getElementById('btnEnroll');
const btnVerify = document.getElementById('btnVerify');
const btnClear  = document.getElementById('btnClear');
const btnRelock = document.getElementById('btnRelock');

const userIdEl = document.getElementById('userId');
const thrEl    = document.getElementById('threshold');

const statusEl    = document.getElementById('status');
const savedInfoEl = document.getElementById('savedInfo');
const distEl      = document.getElementById('distance');
const resultEl    = document.getElementById('result');

const lockedBox   = document.getElementById('lockedBox');
const unlockedBox = document.getElementById('unlockedBox');

let modelsLoaded = false;
let cameraOn = false;
let drawLoop = null;

const LS_KEY_PREFIX = 'face_auth_descriptor:'; // face_auth_descriptor:<userId>

function setStatus(msg) { statusEl.textContent = msg; }
function setResult(msg) { resultEl.textContent = msg; }
function setDistance(val) { distEl.textContent = val ?? '—'; }

function getKey(userId) {
  return `${LS_KEY_PREFIX}${userId}`;
}

function loadSavedInfo() {
  const userId = (userIdEl.value || '').trim();
  if (!userId) {
    savedInfoEl.textContent = '—';
    return;
  }
  const raw = localStorage.getItem(getKey(userId));
  if (!raw) {
    savedInfoEl.textContent = 'Não cadastrado';
  } else {
    try {
      const obj = JSON.parse(raw);
      savedInfoEl.textContent = `Cadastrado (em ${new Date(obj.savedAt).toLocaleString()})`;
    } catch {
      savedInfoEl.textContent = 'Cadastrado (formato antigo)';
    }
  }
}

async function ensureModels() {
  if (modelsLoaded) return;
  setStatus('Carregando modelos...');
  // Os modelos devem estar na pasta /models
  await faceapi.nets.ssdMobilenetv1.loadFromUri('./models');
  await faceapi.nets.faceLandmark68Net.loadFromUri('./models');
  await faceapi.nets.faceRecognitionNet.loadFromUri('./models');
  modelsLoaded = true;
  setStatus('Modelos carregados ✅');
}

async function startCamera() {
  await ensureModels();

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'user' },
      audio: false
    });
    video.srcObject = stream;
    await video.play();
    cameraOn = true;

    btnEnroll.disabled = false;
    btnVerify.disabled = false;

    setStatus('Câmera ligada ✅');
    startOverlayLoop();
  } catch (err) {
    console.error(err);
    setStatus('Erro ao ligar câmera. Verifique permissões.');
  }
}

function stopCamera() {
  if (!video.srcObject) return;
  const tracks = video.srcObject.getTracks();
  tracks.forEach(t => t.stop());
  video.srcObject = null;
  cameraOn = false;
  btnEnroll.disabled = true;
  btnVerify.disabled = true;
  stopOverlayLoop();
}

function stopOverlayLoop() {
  if (drawLoop) {
    cancelAnimationFrame(drawLoop);
    drawLoop = null;
  }
  const ctx = overlay.getContext('2d');
  ctx.clearRect(0, 0, overlay.width, overlay.height);
}

function fitCanvasToVideo() {
  const w = video.videoWidth || 0;
  const h = video.videoHeight || 0;
  if (!w || !h) return;

  // mantém canvas com o mesmo tamanho interno do vídeo
  if (overlay.width !== w) overlay.width = w;
  if (overlay.height !== h) overlay.height = h;
}

async function detectSingleFaceDescriptor() {
  if (!cameraOn) throw new Error('Câmera desligada.');

  fitCanvasToVideo();

  // detecta UMA face e já retorna descritor (embedding)
  const detection = await faceapi
    .detectSingleFace(video, new faceapi.SsdMobilenetv1Options({ minConfidence: 0.6 }))
    .withFaceLandmarks()
    .withFaceDescriptor();

  if (!detection) {
    throw new Error('Nenhuma face detectada. Aproximar e melhorar iluminação.');
  }

  return detection; // { detection, landmarks, descriptor }
}

function saveDescriptor(userId, descriptor) {
  // descriptor é Float32Array (128)
  const payload = {
    savedAt: Date.now(),
    descriptor: Array.from(descriptor) // converte para salvar em JSON
  };
  localStorage.setItem(getKey(userId), JSON.stringify(payload));
}

function loadDescriptor(userId) {
  const raw = localStorage.getItem(getKey(userId));
  if (!raw) return null;
  try {
    const obj = JSON.parse(raw);
    if (!obj?.descriptor?.length) return null;
    return new Float32Array(obj.descriptor);
  } catch {
    return null;
  }
}

function unlockUI(userId, distance, threshold) {
  lockedBox.classList.add('hidden');
  unlockedBox.classList.remove('hidden');
  setResult(`LIBERADO para "${userId}"`);
  setDistance(distance.toFixed(4) + ` (thr ${threshold.toFixed(2)})`);
}

function lockUI() {
  unlockedBox.classList.add('hidden');
  lockedBox.classList.remove('hidden');
  setResult('—');
  setDistance(null);
}

async function enroll() {
  const userId = (userIdEl.value || '').trim();
  if (!userId) {
    setStatus('Informe um ID de usuário.');
    return;
  }

  try {
    setStatus('Detectando face para cadastro...');
    const det = await detectSingleFaceDescriptor();
    saveDescriptor(userId, det.descriptor);
    setStatus(`Face cadastrada ✅ (${userId})`);
    loadSavedInfo();
  } catch (e) {
    setStatus(`Falha no cadastro: ${e.message}`);
  }
}

async function verify() {
  const userId = (userIdEl.value || '').trim();
  if (!userId) {
    setStatus('Informe um ID de usuário.');
    return;
  }

  const saved = loadDescriptor(userId);
  if (!saved) {
    setStatus('Nenhuma face cadastrada para esse usuário.');
    return;
  }

  const threshold = parseFloat(thrEl.value || '0.45');

  try {
    setStatus('Detectando face para verificação...');
    const det = await detectSingleFaceDescriptor();

    // face-api: distância euclidiana entre descritores
    const distance = faceapi.euclideanDistance(det.descriptor, saved);

    // regra: quanto MENOR a distância, mais parecido
    // thresholds comuns ficam ~0.35 a 0.60 dependendo do cenário
    setDistance(distance.toFixed(4) + ` (thr ${threshold.toFixed(2)})`);

    if (distance <= threshold) {
      setStatus('Match ✅');
      unlockUI(userId, distance, threshold);
    } else {
      setStatus('Não bateu ❌');
      setResult('NEGADO');
    }
  } catch (e) {
    setStatus(`Falha na verificação: ${e.message}`);
  }
}

function clearEnroll() {
  const userId = (userIdEl.value || '').trim();
  if (!userId) {
    setStatus('Informe um ID de usuário para limpar.');
    return;
  }
  localStorage.removeItem(getKey(userId));
  setStatus(`Cadastro removido (${userId}).`);
  loadSavedInfo();
  lockUI();
}

function startOverlayLoop() {
  const ctx = overlay.getContext('2d');

  const loop = async () => {
    try {
      if (cameraOn && modelsLoaded && video.readyState >= 2) {
        fitCanvasToVideo();

        // desenha um retângulo simples se achar face
        const det = await faceapi.detectSingleFace(
          video,
          new faceapi.SsdMobilenetv1Options({ minConfidence: 0.6 })
        );

        ctx.clearRect(0, 0, overlay.width, overlay.height);

        if (det) {
          const { x, y, width, height } = det.box;
          ctx.lineWidth = 3;
          ctx.strokeStyle = 'rgba(80,160,255,0.9)';
          ctx.strokeRect(x, y, width, height);
        }
      }
    } catch {
      // ignora erros pontuais no loop
    }

    drawLoop = requestAnimationFrame(loop);
  };

  loop();
}

// Eventos
btnStart.addEventListener('click', async () => {
  if (!cameraOn) {
    await startCamera();
    btnStart.textContent = 'Parar câmera';
  } else {
    stopCamera();
    btnStart.textContent = 'Iniciar câmera';
    setStatus('Câmera desligada.');
  }
});

btnEnroll.addEventListener('click', enroll);
btnVerify.addEventListener('click', verify);
btnClear.addEventListener('click', clearEnroll);

btnRelock.addEventListener('click', () => {
  lockUI();
  setStatus('Bloqueado novamente.');
});

userIdEl.addEventListener('input', () => {
  loadSavedInfo();
  lockUI();
});

// Init
loadSavedInfo();
lockUI();
setStatus('Aguardando iniciar câmera...');
