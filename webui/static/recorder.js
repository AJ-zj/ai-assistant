const DATABASE_NAME = "sterlet-local-recorder";
const DATABASE_VERSION = 1;
const RECORDINGS_STORE = "recordings";
const CHUNKS_STORE = "recording_chunks";
const CHUNK_INTERVAL_MS = 5000;

function requestValue(request) {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error || new Error("本地录音数据库读取失败"));
  });
}

function transactionDone(transaction) {
  return new Promise((resolve, reject) => {
    transaction.oncomplete = () => resolve();
    transaction.onerror = () => reject(transaction.error || new Error("本地录音数据库写入失败"));
    transaction.onabort = () => reject(transaction.error || new Error("本地录音数据库写入已取消"));
  });
}

function openDatabase() {
  if (!window.indexedDB) return Promise.reject(new Error("当前浏览器不支持本地录音保存。"));
  return new Promise((resolve, reject) => {
    const request = window.indexedDB.open(DATABASE_NAME, DATABASE_VERSION);
    request.onupgradeneeded = () => {
      const database = request.result;
      if (!database.objectStoreNames.contains(RECORDINGS_STORE)) {
        database.createObjectStore(RECORDINGS_STORE, { keyPath: "id" });
      }
      if (!database.objectStoreNames.contains(CHUNKS_STORE)) {
        const chunks = database.createObjectStore(CHUNKS_STORE, { keyPath: ["recordingId", "index"] });
        chunks.createIndex("recordingId", "recordingId", { unique: false });
      }
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error || new Error("无法打开本地录音数据库。"));
    request.onblocked = () => reject(new Error("录音数据库正被其他页面占用，请关闭重复打开的工作台后重试。"));
  });
}

function formatDuration(milliseconds) {
  const totalSeconds = Math.max(0, Math.floor(milliseconds / 1000));
  const hours = Math.floor(totalSeconds / 3600);
  const minutes = Math.floor((totalSeconds % 3600) / 60);
  const seconds = totalSeconds % 60;
  return [hours, minutes, seconds].map((value) => String(value).padStart(2, "0")).join(":");
}

function formatFileDate(timestamp) {
  const date = new Date(timestamp);
  const pad = (value) => String(value).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}_${pad(date.getHours())}-${pad(date.getMinutes())}-${pad(date.getSeconds())}`;
}

function audioExtension(mimeType) {
  if (mimeType.includes("mp4")) return "m4a";
  if (mimeType.includes("ogg")) return "ogg";
  return "webm";
}

function recordingFileName(recording) {
  const prefix = recording.status === "recovered" ? "恢复录音" : "录音";
  return `${prefix}-${formatFileDate(recording.createdAt)}.${audioExtension(recording.mimeType || "audio/webm")}`;
}

function humanSize(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "音频文件";
  const units = ["B", "KB", "MB", "GB"];
  let size = bytes;
  let unit = 0;
  while (size >= 1024 && unit < units.length - 1) {
    size /= 1024;
    unit += 1;
  }
  return `${size < 10 && unit > 0 ? size.toFixed(1) : Math.round(size)} ${units[unit]}`;
}

function newId() {
  return globalThis.crypto?.randomUUID?.() || `recording-${Date.now()}-${Math.random().toString(36).slice(2)}`;
}

export function initRecorder() {
  const byId = (id) => document.getElementById(id);
  const panel = byId("recorder-panel");
  const status = byId("recorder-status");
  const globalStatus = byId("recorder-global-status");
  const timer = byId("recorder-timer");
  const hint = byId("recorder-hint");
  const startButton = byId("recorder-start");
  const stopButton = byId("recorder-stop");
  const autoStart = byId("recorder-auto-start");
  const meter = byId("recorder-meter");
  const recordingsList = byId("recordings-list");
  const recordingsEmpty = byId("recordings-empty");
  const recordingsCount = byId("recordings-count");
  const recordingsError = byId("recordings-error");
  const fallbackDownload = byId("recorder-fallback-download");
  const meterBars = Array.from({ length: 30 }, () => {
    const bar = document.createElement("span");
    bar.className = "recorder-meter-bar";
    meter.append(bar);
    return bar;
  });

  let databasePromise;
  let recorder = null;
  let stream = null;
  let audioContext = null;
  let analyser = null;
  let meterFrame = 0;
  let timerInterval = 0;
  let startedAt = 0;
  let activeRecordingId = "";
  let activeMimeType = "audio/webm";
  let chunkIndex = 0;
  let chunks = [];
  let pendingChunkWrites = Promise.resolve();
  let storageFailure = null;
  let stopMessage = "";
  let refreshSeq = 0;
  let fallbackClearTimer = 0;
  let fallbackUrl = "";
  let autoStartSetting = false;
  const objectUrls = new Set();

  try {
    autoStartSetting = localStorage.getItem("sterlet-recorder-auto-start") === "true";
  } catch {
    // The recorder remains usable if local settings are unavailable.
  }
  autoStart.checked = autoStartSetting;

  function getDatabase() {
    if (!databasePromise) {
      databasePromise = openDatabase().then((database) => {
        database.onversionchange = () => { database.close(); databasePromise = undefined; };
        return database;
      }).catch((error) => {
        databasePromise = undefined;
        throw error;
      });
    }
    return databasePromise;
  }

  async function saveDraft(recording) {
    const database = await getDatabase();
    const transaction = database.transaction(RECORDINGS_STORE, "readwrite");
    const done = transactionDone(transaction);
    transaction.objectStore(RECORDINGS_STORE).put(recording);
    await done;
  }

  async function saveChunk(chunk) {
    const database = await getDatabase();
    const transaction = database.transaction(CHUNKS_STORE, "readwrite");
    const done = transactionDone(transaction);
    transaction.objectStore(CHUNKS_STORE).put(chunk);
    await done;
  }

  async function readChunks(recordingId) {
    const database = await getDatabase();
    const transaction = database.transaction(CHUNKS_STORE, "readonly");
    const done = transactionDone(transaction);
    const chunksForRecording = await requestValue(
      transaction.objectStore(CHUNKS_STORE).index("recordingId").getAll(IDBKeyRange.only(recordingId)),
    );
    await done;
    return chunksForRecording.sort((left, right) => left.index - right.index);
  }

  async function finishDraft(recording) {
    const database = await getDatabase();
    const transaction = database.transaction([RECORDINGS_STORE, CHUNKS_STORE], "readwrite");
    const done = transactionDone(transaction);
    transaction.objectStore(RECORDINGS_STORE).put(recording);
    const cursorRequest = transaction.objectStore(CHUNKS_STORE)
      .index("recordingId").openCursor(IDBKeyRange.only(recording.id));
    cursorRequest.onsuccess = () => {
      const cursor = cursorRequest.result;
      if (cursor) {
        cursor.delete();
        cursor.continue();
      }
    };
    await done;
  }

  async function removeRecordingFromDatabase(recordingId) {
    const database = await getDatabase();
    const transaction = database.transaction([RECORDINGS_STORE, CHUNKS_STORE], "readwrite");
    const done = transactionDone(transaction);
    transaction.objectStore(RECORDINGS_STORE).delete(recordingId);
    const cursorRequest = transaction.objectStore(CHUNKS_STORE)
      .index("recordingId").openCursor(IDBKeyRange.only(recordingId));
    cursorRequest.onsuccess = () => {
      const cursor = cursorRequest.result;
      if (cursor) {
        cursor.delete();
        cursor.continue();
      }
    };
    await done;
  }

  async function loadAndRecoverRecordings() {
    const database = await getDatabase();
    const transaction = database.transaction(RECORDINGS_STORE, "readonly");
    const done = transactionDone(transaction);
    const saved = await requestValue(transaction.objectStore(RECORDINGS_STORE).getAll());
    await done;

    for (const draft of saved.filter((item) => item.status === "recording" && item.id !== activeRecordingId)) {
      const partialChunks = await readChunks(draft.id);
      const blob = new Blob(partialChunks.map((item) => item.blob), { type: draft.mimeType || "audio/webm" });
      if (!blob.size) {
        await removeRecordingFromDatabase(draft.id);
        continue;
      }
      const lastChunk = partialChunks.at(-1);
      await finishDraft({
        ...draft,
        status: "recovered",
        durationMs: lastChunk?.durationMs || partialChunks.length * CHUNK_INTERVAL_MS,
        sizeBytes: blob.size,
        blob,
        recoveredAt: Date.now(),
      });
    }

    const refreshed = database.transaction(RECORDINGS_STORE, "readonly");
    const refreshedDone = transactionDone(refreshed);
    const recordings = await requestValue(refreshed.objectStore(RECORDINGS_STORE).getAll());
    await refreshedDone;
    return recordings
      .filter((item) => item.status === "saved" || item.status === "recovered")
      .sort((left, right) => right.createdAt - left.createdAt);
  }

  function showStorageError(message = "无法读取本机录音。请检查浏览器存储空间或权限后重试。") {
    recordingsError.textContent = message;
    recordingsError.hidden = false;
  }

  function clearStorageError() {
    recordingsError.textContent = "";
    recordingsError.hidden = true;
  }

  function renderRecordings(recordings) {
    for (const url of objectUrls) URL.revokeObjectURL(url);
    objectUrls.clear();
    recordingsList.replaceChildren();
    recordingsCount.textContent = `${recordings.length} 段`;
    recordingsEmpty.hidden = recordings.length > 0;

    for (const recording of recordings) {
      const article = document.createElement("article");
      article.className = "recording-item";
      const header = document.createElement("div");
      header.className = "recording-item-header";
      const heading = document.createElement("h3");
      heading.textContent = recording.status === "recovered" ? "已恢复的录音" : "录音";
      const badge = document.createElement("span");
      badge.className = `badge${recording.status === "recovered" ? " badge-warning" : ""}`;
      badge.textContent = recording.status === "recovered" ? "意外中断后恢复" : "已保存";
      heading.append(" ", badge);

      const details = document.createElement("p");
      const date = new Date(recording.createdAt);
      const dateText = Number.isNaN(date.valueOf())
        ? "时间未知"
        : new Intl.DateTimeFormat("zh-CN", { dateStyle: "medium", timeStyle: "short" }).format(date);
      details.textContent = `${dateText} · ${formatDuration(recording.durationMs)} · ${humanSize(recording.sizeBytes)}`;
      header.append(heading, details);

      const audio = document.createElement("audio");
      audio.controls = true;
      audio.preload = "none";
      audio.setAttribute("aria-label", `试听${heading.textContent}`);
      const url = URL.createObjectURL(recording.blob);
      objectUrls.add(url);
      audio.src = url;

      const actions = document.createElement("div");
      actions.className = "recording-item-actions";
      const download = document.createElement("a");
      download.className = "btn";
      download.href = url;
      download.download = recordingFileName(recording);
      download.textContent = "下载";
      const remove = document.createElement("button");
      remove.className = "btn btn-danger";
      remove.type = "button";
      remove.textContent = "删除";
      remove.setAttribute("aria-label", `删除${heading.textContent}`);
      remove.addEventListener("click", async () => {
        if (!window.confirm("删除这段录音？删除后无法恢复。")) return;
        remove.disabled = true;
        try {
          await removeRecordingFromDatabase(recording.id);
          await refreshRecordings();
        } catch {
          remove.disabled = false;
          showStorageError("删除失败，请稍后重试。录音仍保存在本机。 ");
        }
      });
      actions.append(download, remove);
      article.append(header, audio, actions);
      recordingsList.append(article);
    }
  }

  async function refreshRecordings() {
    const seq = ++refreshSeq;
    try {
      const recordings = await loadAndRecoverRecordings();
      if (seq !== refreshSeq) return true;
      clearStorageError();
      renderRecordings(recordings);
      return true;
    } catch (error) {
      if (seq !== refreshSeq) return false;
      showStorageError(error instanceof Error ? error.message : undefined);
      return false;
    }
  }

  function setPanelState(state, message, helperText) {
    panel.dataset.state = state;
    status.textContent = message;
    globalStatus.hidden = state !== "recording";
    if (helperText) hint.textContent = helperText;
  }

  function describeMicrophoneError(error) {
    if (error?.name === "NotAllowedError" || error?.name === "PermissionDeniedError") {
      return "麦克风权限未开启。请在浏览器地址栏的权限设置中允许麦克风后重试。";
    }
    if (error?.name === "NotFoundError" || error?.name === "DevicesNotFoundError") {
      return "没有找到可用的麦克风，请连接麦克风后重试。";
    }
    if (error?.name === "NotReadableError" || error?.name === "TrackStartError") {
      return "麦克风暂时无法读取，可能正被其他应用占用。";
    }
    if (error?.name === "SecurityError") {
      return "浏览器只允许在 HTTPS 或本机地址中使用麦克风。";
    }
    return error?.message || "无法启动录音，请检查麦克风设置后重试。";
  }

  function stopMeter() {
    if (meterFrame) cancelAnimationFrame(meterFrame);
    meterFrame = 0;
    analyser = null;
    for (const bar of meterBars) bar.style.setProperty("--bar-height", "8%");
    if (audioContext) {
      void audioContext.close().catch(() => {});
      audioContext = null;
    }
  }

  function releaseMicrophone() {
    stopMeter();
    stream?.getTracks().forEach((track) => track.stop());
    stream = null;
  }

  function drawMeter() {
    if (!analyser) return;
    const levels = new Uint8Array(analyser.frequencyBinCount);
    const update = () => {
      if (!analyser) return;
      analyser.getByteFrequencyData(levels);
      meterBars.forEach((bar, index) => {
        const sample = levels[Math.floor(index * levels.length / meterBars.length)] / 255;
        const height = Math.max(8, Math.round(sample * 100));
        bar.style.setProperty("--bar-height", `${height}%`);
      });
      meterFrame = requestAnimationFrame(update);
    };
    update();
  }

  function updateTimer() {
    if (startedAt) timer.textContent = formatDuration(Date.now() - startedAt);
  }

  function chooseMimeType() {
    if (typeof MediaRecorder.isTypeSupported !== "function") return "";
    return ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg;codecs=opus"]
      .find((mimeType) => MediaRecorder.isTypeSupported(mimeType)) || "";
  }

  function clearFallbackDownload() {
    if (fallbackClearTimer) {
      window.clearTimeout(fallbackClearTimer);
      fallbackClearTimer = 0;
    }
    fallbackDownload.hidden = true;
    fallbackDownload.removeAttribute("href");
    if (fallbackUrl) URL.revokeObjectURL(fallbackUrl);
    fallbackUrl = "";
  }

  async function startRecording() {
    if (recorder || startButton.disabled) return;
    if (fallbackUrl) {
      setPanelState("error", "请先下载上一段录音", "上一段录音还没有保存到记录列表。先下载备份后，再开始新的录音。 ");
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      setPanelState("error", "浏览器不支持录音", "请使用新版 Chrome、Edge 或 Safari，并通过 HTTPS 或本机地址打开。 ");
      return;
    }

    startButton.disabled = true;
    setPanelState("requesting", "正在申请麦克风权限…", "允许浏览器使用麦克风后，录音会自动开始。 ");
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      for (const track of stream.getAudioTracks()) {
        track.addEventListener("ended", () => {
          stopMessage = "录音设备中断。";
          if (recorder?.state === "recording") recorder.stop();
        }, { once: true });
      }
      const mimeType = chooseMimeType();
      const options = mimeType ? { mimeType } : undefined;
      const nextRecorder = new MediaRecorder(stream, options);
      const createdAt = Date.now();
      activeRecordingId = newId();
      activeMimeType = nextRecorder.mimeType || mimeType || "audio/webm";
      chunkIndex = 0;
      chunks = [];
      storageFailure = null;
      stopMessage = "";
      pendingChunkWrites = Promise.resolve();
      startedAt = createdAt;
      await saveDraft({
        id: activeRecordingId,
        status: "recording",
        createdAt,
        mimeType: activeMimeType,
        durationMs: 0,
      });

      recorder = nextRecorder;
      nextRecorder.addEventListener("dataavailable", (event) => {
        if (!event.data?.size) return;
        const index = chunkIndex++;
        chunks.push(event.data);
        const chunk = {
          recordingId: activeRecordingId,
          index,
          blob: event.data,
          durationMs: Date.now() - startedAt,
        };
        pendingChunkWrites = pendingChunkWrites.then(() => saveChunk(chunk)).catch((error) => {
          storageFailure = error;
          stopMessage = error?.name === "QuotaExceededError"
            ? "本机存储空间不足，录音已停止。"
            : "本地录音写入异常，录音已停止。";
          if (recorder?.state === "recording") recorder.stop();
        });
      });
      nextRecorder.addEventListener("error", () => {
        stopMessage = "录音设备中断。";
        if (nextRecorder.state === "recording") nextRecorder.stop();
      });
      nextRecorder.addEventListener("stop", () => { void saveCompletedRecording(); }, { once: true });

      try {
        const AudioContextClass = window.AudioContext || window.webkitAudioContext;
        if (AudioContextClass) {
          audioContext = new AudioContextClass();
          const source = audioContext.createMediaStreamSource(stream);
          analyser = audioContext.createAnalyser();
          analyser.fftSize = 64;
          source.connect(analyser);
          void audioContext.resume().catch(() => {});
          drawMeter();
        }
      } catch {
        stopMeter();
      }

      nextRecorder.start(CHUNK_INTERVAL_MS);
      setPanelState("recording", "正在录音", "录音每 5 秒写入本机缓存；停止后会自动整理到录音记录。 ");
      startButton.hidden = true;
      startButton.disabled = false;
      stopButton.hidden = false;
      stopButton.disabled = false;
      timer.textContent = "00:00:00";
      timerInterval = window.setInterval(updateTimer, 1000);
    } catch (error) {
      const message = describeMicrophoneError(error);
      recorder = null;
      if (activeRecordingId) {
        try {
          await removeRecordingFromDatabase(activeRecordingId);
        } catch {
          // A leftover empty draft is removed the next time the recorder opens.
        }
      }
      activeRecordingId = "";
      startedAt = 0;
      releaseMicrophone();
      startButton.disabled = false;
      startButton.hidden = false;
      stopButton.hidden = true;
      timer.textContent = "00:00:00";
      setPanelState("error", "录音没有开始", message);
    }
  }

  async function saveCompletedRecording() {
    if (timerInterval) window.clearInterval(timerInterval);
    timerInterval = 0;
    const durationMs = Math.max(0, Date.now() - startedAt);
    const recordingId = activeRecordingId;
    const createdAt = startedAt;
    const mimeType = activeMimeType;
    const interruptedMessage = stopMessage;
    const blob = new Blob(chunks, { type: mimeType });
    setPanelState("saving", "正在保存录音…", "正在整理录音文件，请稍候。 ");
    stopButton.hidden = true;

    try {
      await pendingChunkWrites;
      if (!blob.size) throw storageFailure || new Error("没有录到音频内容，请检查麦克风后重试。 ");
      await finishDraft({
        id: recordingId,
        status: "saved",
        createdAt,
        mimeType,
        durationMs,
        sizeBytes: blob.size,
        blob,
      });
      timer.textContent = formatDuration(durationMs);
      const refreshed = await refreshRecordings();
      if (refreshed) {
        setPanelState("saved", interruptedMessage ? `${interruptedMessage}录音已保存` : "录音已自动保存", "录音只保存在当前浏览器中；下载后可另存到其他位置。 ");
      } else {
        setPanelState("saved", "录音已写入本地，列表刷新失败", "请重新进入录音室或刷新页面查看记录。");
      }
      clearFallbackDownload();
    } catch (error) {
      timer.textContent = formatDuration(durationMs);
      if (blob.size > 0) {
        clearFallbackDownload();
        const url = URL.createObjectURL(blob);
        fallbackUrl = url;
        fallbackDownload.href = url;
        fallbackDownload.download = recordingFileName({ createdAt, mimeType, status: "saved" });
        fallbackDownload.hidden = false;
        setPanelState("error", "录音暂未保存到列表", `${error instanceof Error ? error.message : "本地保存失败。"}请马上下载文件备份。 `);
      } else {
        clearFallbackDownload();
        setPanelState("error", "未录到有效音频", `${error instanceof Error ? error.message : "请检查麦克风后重试。"}`);
      }
    } finally {
      releaseMicrophone();
      recorder = null;
      activeRecordingId = "";
      startedAt = 0;
      chunks = [];
      storageFailure = null;
      stopMessage = "";
      startButton.hidden = false;
      startButton.disabled = Boolean(fallbackUrl);
      stopButton.hidden = true;
      stopButton.disabled = false;
    }
  }

  function stopRecording() {
    if (!recorder || recorder.state !== "recording") return;
    if (timerInterval) window.clearInterval(timerInterval);
    timerInterval = 0;
    updateTimer();
    setPanelState("saving", "正在结束录音…", "录音结束后会自动保存到本机。 ");
    stopButton.disabled = true;
    recorder.stop();
  }

  autoStart.addEventListener("change", () => {
    try {
      localStorage.setItem("sterlet-recorder-auto-start", String(autoStart.checked));
    } catch {
      // The current setting still applies for this page view.
    }
  });
  fallbackDownload.addEventListener("click", () => {
    if (fallbackClearTimer) window.clearTimeout(fallbackClearTimer);
    fallbackClearTimer = window.setTimeout(() => {
      fallbackClearTimer = 0;
      clearFallbackDownload();
      startButton.disabled = false;
      setPanelState("saved", "录音备份已下载", "录音只保存在当前浏览器中；下载后可另存到其他位置。 ");
    }, 3000);
  });
  window.addEventListener("pagehide", () => {
    for (const url of objectUrls) URL.revokeObjectURL(url);
    objectUrls.clear();
  });
  startButton.addEventListener("click", () => { void startRecording(); });
  stopButton.addEventListener("click", stopRecording);

  void refreshRecordings();

  return {
    async activate() {
      const ready = await refreshRecordings();
      const recorderView = byId("recorder-view");
      if (autoStart.checked && ready && !recorder && recorderView && !recorderView.hidden) {
        await startRecording();
      }
    },
  };
}
