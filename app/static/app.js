const state = {
  sourceMode: "preset",
  uploadedWavB64: null,
  activePlot: "quad",
  plotUrls: { quad: "", psd: "" },
};

function encodeMonoWavBase64(samples, sampleRate) {
  const numSamples = samples.length;
  const buffer = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(buffer);

  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + numSamples * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, numSamples * 2, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i++, offset += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }

  let binary = "";
  const bytes = new Uint8Array(buffer);
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
  }
  return "data:audio/wav;base64," + btoa(binary);
}

async function decodeFileTo16kWavB64(file) {
  const arrayBuf = await file.arrayBuffer();
  const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  const decoded = await audioCtx.decodeAudioData(arrayBuf);
  const maxDur = Math.min(decoded.duration, 12.0);
  const targetSr = 16000;
  const offlineCtx = new OfflineAudioContext(1, Math.ceil(maxDur * targetSr), targetSr);
  const src = offlineCtx.createBufferSource();
  src.buffer = decoded;
  src.connect(offlineCtx.destination);
  src.start(0);
  const rendered = await offlineCtx.startRendering();
  await audioCtx.close();
  return encodeMonoWavBase64(rendered.getChannelData(0), targetSr);
}

async function checkHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    const ckptTag = data.robust_checkpoint_loaded ? "已加载训练权重" : "基础初始化权重";
    document.getElementById("statusText").textContent =
      `引擎在线 · ${data.hardware} · ${ckptTag}`;
  } catch (err) {
    document.getElementById("statusText").textContent = "后端离线，请检查服务端口";
  }
}

function setupControls() {
  document.querySelectorAll("#sourceTabs .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#sourceTabs .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.sourceMode = btn.dataset.source;
      document.getElementById("presetBox").classList.toggle("hidden", state.sourceMode !== "preset");
      document.getElementById("uploadBox").classList.toggle("hidden", state.sourceMode !== "upload");
    });
  });

  const slider = document.getElementById("strengthSlider");
  slider.addEventListener("input", () => {
    document.getElementById("strengthVal").textContent = `${ parseFloat(slider.value).toFixed(2) }×`;
  });

  const fileInput = document.getElementById("audioFileInput");
  fileInput.addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const label = document.getElementById("fileNameLabel");
    label.textContent = `正在解码重采样: ${file.name} ...`;
    try {
      state.uploadedWavB64 = await decodeFileTo16kWavB64(file);
      label.textContent = `已就绪 (16kHz Mono): ${file.name}`;
    } catch (err) {
      label.textContent = `音频解码失败，请更换 WAV/MP3 文件`;
      state.uploadedWavB64 = null;
    }
  });

  document.querySelectorAll("#plotTabs .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#plotTabs .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.activePlot = btn.dataset.plot;
      updatePlotView();
    });
  });

  document.getElementById("runBtn").addEventListener("click", runProtectionPipeline);
}

function updatePlotView() {
  const url = state.activePlot === "quad" ? state.plotUrls.quad : state.plotUrls.psd;
  const img = document.getElementById("specImage");
  const ph = document.getElementById("plotPlaceholder");
  if (url) {
    img.src = url + "?t=" + Date.now();
    img.classList.remove("hidden");
    ph.classList.add("hidden");
  }
}

async function runProtectionPipeline() {
  const btn = document.getElementById("runBtn");
  if (state.sourceMode === "upload" && !state.uploadedWavB64) {
    alert("请先上传一段音频文件，或切换至「内置多轨测试曲」模式！");
    return;
  }

  btn.disabled = true;
  btn.textContent = "正在生成对抗微扰并执行克隆攻防评测...";

  const payload = {
    audio_b64: state.sourceMode === "upload" ? state.uploadedWavB64 : null,
    preset_style: document.getElementById("presetSelect").value,
    input_form: document.getElementById("inputFormSelect").value,
    defense_mode: document.getElementById("defenseModeSelect").value,
    strength: parseFloat(document.getElementById("strengthSlider").value),
    channel_attack: document.getElementById("channelAttackSelect").value,
  };

  try {
    const res = await fetch("/api/protect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const errData = await res.json();
      const msg = typeof errData.detail === "string" ? errData.detail : JSON.stringify(errData.detail);
      throw new Error(msg || "推理请求失败");
    }
    const data = await res.json();

    const pres = data.metrics.preservation_v_vs_v_plus;
    const deg = data.metrics.degradation_v_prime_vs_v_minus;

    document.getElementById("p_stoi").textContent = pres.STOI.toFixed(3);
    document.getElementById("p_pesq").textContent = pres.PESQ.toFixed(3);
    document.getElementById("p_sisdr").textContent = pres["SI-SDR"].toFixed(2);
    document.getElementById("p_mos").textContent = pres.MOS.toFixed(3);

    document.getElementById("d_stoi").textContent = deg.STOI.toFixed(3);
    document.getElementById("d_pesq").textContent = deg.PESQ.toFixed(3);
    document.getElementById("d_sisdr").textContent = deg["SI-SDR"].toFixed(2);
    document.getElementById("d_mos").textContent = deg.MOS.toFixed(3);

    document.getElementById("latencyBadge").textContent = `推理耗时: ${data.elapsed_ms} ms`;
    const verdict = document.getElementById("defenseVerdict");
    if (deg["SI-SDR"] < 2.0 || deg.PESQ < 2.3) {
      verdict.textContent = "防御成功：克隆显著失真";
      verdict.style.color = "#10b981";
    } else {
      verdict.textContent = "信道净化警告：建议切换 Robust 模式或提高 λ";
      verdict.style.color = "#f59e0b";
    }

    document.getElementById("aud_v").src = data.audio_urls.v_original;
    document.getElementById("aud_vp").src = data.audio_urls.v_protected;
    document.getElementById("aud_vprime").src = data.audio_urls.v_cloned_clean;
    document.getElementById("aud_vminus").src = data.audio_urls.v_cloned_broken;

    const dlBtn = document.getElementById("downloadProtectedBtn");
    dlBtn.href = data.audio_urls.v_protected;
    dlBtn.classList.remove("disabled");

    state.plotUrls.quad = data.plot_urls.quadruplet_spec;
    state.plotUrls.psd = data.plot_urls.psd_mechanism;
    updatePlotView();
  } catch (err) {
    alert("运行出错: " + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "执行主动防御与 VC 克隆攻防验证";
  }
}

window.addEventListener("DOMContentLoaded", () => {
  checkHealth();
  setupControls();
});
