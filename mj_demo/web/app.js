/* Heuristic 3D Dual-Arm — Minimalist Interactive Playground (100% offline, EN default + ZH toggle) */
(() => {
  "use strict";

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  const LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
  const OVERHEAD_MPP = 0.001875;
  const OV_W = 480;
  const OV_H = 360;
  const OV_SX = OV_W / 320;
  const OV_SY = OV_H / 240;

  const I18N = {
    en: {
      pageTitle: "Heuristic 3D Dual-Arm",
      brandName: "Heuristic 3D Dual-Arm",
      navAria: "Main views",
      tabLive: "Live Control",
      tabVideos: "Videos",
      tabCode: "Source & Brain",
      tabBench: "Benchmarks",
      visionOnly: "Vision Only",
      visionAlert: "Isolation Issue",
      githubAria: "Open GitHub repository",
      envBarAria: "Environment and camera quality controls",
      envGeneralOnly: "Generalized 23.1 KB mode only",
      viewportAria: "Live 3D dual-arm viewport. Drag blocks to perturb",
      viewportAlt: "Live 3D dual-arm viewport",
      cameraAria: "Camera presets",
      camCinema: "Cinema",
      camCloseUp: "Close-Up",
      camTopDown: "Top-Down",
      slotAria: "Letter slot progress",
      statusRunning: "Running",
      statusPerturb: "Perturbed",
      statusDone: "Solved",
      statusPaused: "Paused",
      recStart: "● Record",
      recStop: (s) => `■ Stop ${s}s`,
      recSaving: "Saving…",
      recAria: "Record video",
      downloadClip: "Download",
      previewClip: "Preview",
      collapse: "Hide",
      previewTitle: (mb) => `Clip Preview · ${mb} MB`,
      bannerPerturb: "Perturbed — re-tracking live",
      bannerSolved: (w) => `${w} solved`,
      bannerQueueNext: (w, next) => `${w} done — next ${next}`,
      jointTitle: "14-Joint Live Motion",
      gripForce: (l, r) => `Grip L ${l} · R ${r} N`,
      leftArm: "Left Arm (7-DoF)",
      rightArm: "Right Arm (7-DoF)",
      gripLabel: "Grip",
      controlRailAria: "Control panel",
      versionTaskTitle: "Version & Task",
      versionAria: "Algorithm version",
      verSimple: "Minimal 4.38 KB",
      verGeneral: "Generalized 23.1 KB",
      verSimpleCode: "Minimal · 4.38 KB",
      verGeneralCode: "Generalized · 23.1 KB + 511 B",
      taskAria: "Task selector",
      taskS1: "Spell JEPA",
      taskS2: "Clutter JEPA",
      taskS3: "Custom Word",
      wordPlaceholder: "Word or queue, e.g. JEPA, CODE",
      wordAria: "Target word or queue",
      runBtn: "Run",
      presetAria: "Word presets",
      queueAria: "Queue progress",
      actionAria: "Quick actions",
      actPerturb: "Perturb",
      actReset: "Reset",
      actPause: "Pause",
      actResume: "Resume",
      dragTitle: "Overhead Drag",
      aiOverlay: "AI Vision",
      overheadAria: "Overhead desk drag view",
      wristLAlt: "Left wrist camera",
      wristRAlt: "Right wrist camera",
      wristLeft: "Left Wrist",
      wristRight: "Right Wrist",
      drawerTitle: "Environment & Noise",
      stateClean: "Clean",
      stateActive: "Active",
      optColor: "Style",
      colorMaple: "Wood",
      colorPastel: "Pastel",
      optSpacing: "Gap",
      spaceNormal: "14 mm",
      spaceTight: "Tight",
      slNoiseLabel: "Noise",
      slBrightLabel: "Light",
      slBlurLabel: "Blur",
      degHarsh: "Harsh",
      degClear: "Reset",
      dragLabel: (ch) => `Drag ${ch}`,
      refreshBtn: "Refresh",
      codeSwitchAria: "Source version switch",
      codeTitleSimple: "Minimal · Zero Weights",
      codeTitleGeneral: "Generalized · With 511 B Brain",
      codeLoading: "Loading source...",
      codeLoadError: (e) => `Failed to load source (${e})`,
      copyCode: "Copy Code",
      copiedOk: "Code copied",
      copyFail: "Copy failed",
      zeroViolations: "0 Violations",
      violationsCount: (n) => `${n} Violations`,
      brainTitle: "511-Byte Vision Brain",
      decodeAnimate: "Decode 26 Letters",
      decodeInstant: "Show All",
      decodeIdle: "Decode live to inspect all 26 letter templates",
      decodeWorking: "Decoding 26 letters live…",
      decodeDoneInstant: (ms) => `Decoded in ${ms} ms`,
      decodeDoneAnim: (b, ms) => `Decoded 26 letters (${b} B, ${ms} ms)`,
      protoAria: "26 letter templates",
      videoMissing: "Video pending",
      videoSimpleTitle: "Minimal · 4.38 KB",
      videoSimpleSub: "4 colored blocks · 100/100 perturbation recovery",
      videoSimpleStats: [
        ["Weights", "None"],
        ["Blind 200-ep", "99.5%"],
        ["Perturb", "100%"],
      ],
      videoGenTitle: "Generalized · 23.1 KB + 511 B",
      videoGenSub: "Three-stage live run · 9.8 KB zstd-19 total",
      videoGenStats: [
        ["Stage 1", "95%"],
        ["Stage 2", "91%"],
        ["S3 Slot", "81.2%"],
      ],
      benchSimpleTitle: "Minimal · 4.38 KB (4,489 B)",
      benchSimpleSub: "200 blind trials · Zero external weights · 95% LB 97.65%",
      benchOverall: "Overall Pass",
      benchClean: "Clean",
      benchPerturb: "Perturbed",
      benchSlotFit: "Per-Slot Accuracy",
      benchGenTitle: "Generalized · 23.1 KB + 511 B",
      benchGenSub: "300 blind trials · 9.8 KB zstd-19 · 95% LB 72.65%",
      benchS1Hero: "Overall 300-ep",
      benchS1: "Stage 1 · Perturbed",
      benchS1Note: (s, lb) => `Slot fit ${s} · 95% LB ${lb}`,
      benchS2: "Stage 2 · Clutter (10–16 dist.)",
      benchS2Note: (s, lb) => `Slot fit ${s} · 95% LB ${lb}`,
      benchS3: "Stage 3 · Unseen Words & Font (verdanab)",
      benchS3Note: (s, lb) => `Slot fit ${s} · 95% LB ${lb}`,
      benchBrainTitle: "511-Byte Zero-Shot Vision Brain",
      benchBrainSub: "Recognizes 3D blocks without 3D training",
      benchMaple: "Uniform Maple",
      benchMapleNote: (n) => `${n}/${n} exact`,
      benchPastel: "Random Pastel",
      benchPastelNote: (ok, n) => `${ok}/${n} exact`,
      toastSimple: "Switched to Minimal 4.38 KB",
      toastGeneral: "Switched to Generalized 23.1 KB",
      toastWordErr: "Enter 2–9 English letters",
      toastQueueStart: (q) => `Queue started · ${q}`,
      toastSpellStart: (w) => `Spelling ${w}`,
      toastPerturbed: (ch) => (ch ? `Perturbed ${ch}` : "Block perturbed"),
      toastReset: "Desk reset",
      toastPastel: "Switched to random pastel",
      toastMaple: "Switched to uniform maple",
      toastTight: "Switched to tight spacing",
      toastNormal: "Switched to normal spacing",
      toastHarsh: "Harsh noise preset applied",
      toastClean: "Restored clean image",
      toastRecStart: "Recording clip",
      toastRecDone: (s) => `Clip saved (${s}s)`,
      toastRefreshed: "Benchmarks refreshed",
      toastVidRefreshed: "Videos refreshed",
      toastMetaErr: (e) => `Load error (${e})`,
      toastCmdErr: "Command failed",
      toastModelMissing: "Model file not found",
    },
    zh: {
      pageTitle: "启发式 3D 双臂机械臂",
      brandName: "启发式 3D 双臂机械臂",
      navAria: "主视图切换",
      tabLive: "实时操控",
      tabVideos: "演示视频",
      tabCode: "算法源码",
      tabBench: "实测数据",
      visionOnly: "纯视觉隔离",
      visionAlert: "隔离异常",
      githubAria: "打开 GitHub 仓库",
      envBarAria: "环境与画质选项",
      envGeneralOnly: "仅泛化 23.1 KB 模式可调",
      viewportAria: "实时三维机械臂主画面，按住木块可拖动扰动",
      viewportAlt: "3D 双臂机械臂实时画面",
      cameraAria: "机位切换",
      camCinema: "电影",
      camCloseUp: "特写",
      camTopDown: "俯视",
      slotAria: "字母到位进度",
      statusRunning: "运行中",
      statusPerturb: "扰动中",
      statusDone: "完成",
      statusPaused: "已暂停",
      recStart: "● 录制",
      recStop: (s) => `■ 停止 ${s}s`,
      recSaving: "保存中…",
      recAria: "录制视频",
      downloadClip: "下载短片",
      previewClip: "预览",
      collapse: "收起",
      previewTitle: (mb) => `短片预览 · ${mb} MB`,
      bannerPerturb: "扰动中，双臂正在重新追踪",
      bannerSolved: (w) => `${w} 已完成`,
      bannerQueueNext: (w, next) => `${w} 完成，切换 ${next}`,
      jointTitle: "14 关节实时律动",
      gripForce: (l, r) => `左爪 ${l} · 右爪 ${r} N`,
      leftArm: "左臂 7 轴",
      rightArm: "右臂 7 轴",
      gripLabel: "爪",
      controlRailAria: "操控面板",
      versionTaskTitle: "版本与任务",
      versionAria: "算法版本切换",
      verSimple: "极简 4.38 KB",
      verGeneral: "泛化 23.1 KB",
      verSimpleCode: "极简版 · 4.38 KB",
      verGeneralCode: "泛化版 · 23.1 KB + 511 B",
      taskAria: "泛化任务选择",
      taskS1: "拼 JEPA",
      taskS2: "杂乱 JEPA",
      taskS3: "自由拼词",
      wordPlaceholder: "输入单词或队列，如 JEPA, CODE",
      wordAria: "目标单词或队列",
      runBtn: "执行",
      presetAria: "常用词预设",
      queueAria: "队列进度",
      actionAria: "常用操控",
      actPerturb: "随机扰动",
      actReset: "重排",
      actPause: "暂停",
      actResume: "继续",
      dragTitle: "俯视拖拽",
      aiOverlay: "AI 透视",
      overheadAria: "俯视交互桌面，拖动木块施力",
      wristLAlt: "左腕相机",
      wristRAlt: "右腕相机",
      wristLeft: "左腕",
      wristRight: "右腕",
      drawerTitle: "环境与画质选项",
      stateClean: "原图",
      stateActive: "压测中",
      optColor: "配色",
      colorMaple: "原木",
      colorPastel: "多色",
      optSpacing: "间距",
      spaceNormal: "14 mm",
      spaceTight: "紧凑",
      slNoiseLabel: "噪点",
      slBrightLabel: "亮度",
      slBlurLabel: "模糊",
      degHarsh: "恶劣",
      degClear: "复位",
      dragLabel: (ch) => `拖动 ${ch}`,
      refreshBtn: "刷新",
      codeSwitchAria: "源码版本切换",
      codeTitleSimple: "极简版 · 零外部参数",
      codeTitleGeneral: "泛化版 · 含 511 B 视觉大脑",
      codeLoading: "正在读取源码…",
      codeLoadError: (e) => `读取源码失败（${e}）`,
      copyCode: "复制代码",
      copiedOk: "已复制代码",
      copyFail: "复制失败",
      zeroViolations: "零违规",
      violationsCount: (n) => `${n} 项违规`,
      brainTitle: "511 字节视觉大脑",
      decodeAnimate: "现场解码 26 字母",
      decodeInstant: "全部展开",
      decodeIdle: "点击按钮，实时还原 26 个字母图形",
      decodeWorking: "正在逐个还原 26 个字母…",
      decodeDoneInstant: (ms) => `解码完成，耗时 ${ms} ms`,
      decodeDoneAnim: (b, ms) => `已还原 26 个字母（${b} B，${ms} ms）`,
      protoAria: "26 个字母原型网格",
      videoMissing: "视频待生成",
      videoSimpleTitle: "极简版 · 4.38 KB",
      videoSimpleSub: "4 彩色块 · 100/100 扰动全恢复",
      videoSimpleStats: [
        ["参数", "零外部参数"],
        ["200 局盲测", "99.5%"],
        ["扰动恢复", "100%"],
      ],
      videoGenTitle: "泛化版 · 23.1 KB + 511 B",
      videoGenSub: "三关全能展示 · 9.8 KB zstd-19 总计",
      videoGenStats: [
        ["第一关", "95%"],
        ["第二关", "91%"],
        ["未见字体单格", "81.2%"],
      ],
      benchSimpleTitle: "极简版 · 4.38 KB (4,489 B)",
      benchSimpleSub: "200 局盲测 · 零外部参数 · 95% 下界 97.65%",
      benchOverall: "总计通过",
      benchClean: "常规",
      benchPerturb: "扰动",
      benchSlotFit: "单格到位率",
      benchGenTitle: "泛化版 · 23.1 KB + 511 B",
      benchGenSub: "300 局盲测 · 9.8 KB zstd-19 · 95% 下界 72.65%",
      benchS1Hero: "300 局总计",
      benchS1: "第一关 抗扰动",
      benchS1Note: (s, lb) => `单格到位 ${s} · 95% 下界 ${lb}`,
      benchS2: "第二关 杂乱（10–16 干扰块）",
      benchS2Note: (s, lb) => `单格到位 ${s} · 95% 下界 ${lb}`,
      benchS3: "第三关 未见新词与字体 (verdanab)",
      benchS3Note: (s, lb) => `单格到位 ${s} · 95% 下界 ${lb}`,
      benchBrainTitle: "511 B 零样本视觉大脑",
      benchBrainSub: "未经任何三维画面训练，直接识别字母",
      benchMaple: "原木统一色",
      benchMapleNote: (n) => `${n}/${n} 全部认对`,
      benchPastel: "随机多色",
      benchPastelNote: (ok, n) => `${ok}/${n} 认对`,
      toastSimple: "已切到极简 4.38 KB",
      toastGeneral: "已切到泛化 23.1 KB",
      toastWordErr: "请输入 2–9 个英文字母",
      toastQueueStart: (q) => `队列已启动 · ${q}`,
      toastSpellStart: (w) => `开始拼词 ${w}`,
      toastPerturbed: (ch) => (ch ? `已扰动木块 ${ch}` : "已扰动木块"),
      toastReset: "已重新排布",
      toastPastel: "已切换为随机多色",
      toastMaple: "已切换为原木色",
      toastTight: "已切换为紧凑间距",
      toastNormal: "已切换为常规间距",
      toastHarsh: "已应用恶劣画质预设",
      toastClean: "已恢复原图",
      toastRecStart: "开始录制短片",
      toastRecDone: (s) => `录制完成（${s}s）`,
      toastRefreshed: "已刷新实测数据",
      toastVidRefreshed: "已刷新视频列表",
      toastMetaErr: (e) => `读取数据失败（${e}）`,
      toastCmdErr: "指令执行失败",
      toastModelMissing: "未找到模型文件",
    },
  };

  let lang = "en";
  try {
    const saved = localStorage.getItem("hj_lang");
    if (saved === "zh" || saved === "en") lang = saved;
  } catch {
    /* ignore storage restrictions */
  }

  function t(key, ...args) {
    const val = (I18N[lang] && I18N[lang][key]) ?? I18N.en[key] ?? key;
    return typeof val === "function" ? val(...args) : val;
  }

  let meta = null;
  let state = null;
  let activeTab = "live";
  let activeCodeKey = "color_3kb";
  let lastGeneralMode = "general_s1";
  let lastCodeData = null;
  let brain511 = null;
  let brainDecodeState = "idle"; // idle | working | instant | anim
  let brainDecodeMs = "0.0";
  let decodeTimer = null;

  let aiOverlayOn = true;
  let degSendTimer = null;
  let lastRecording = null;
  let sliderDragging = false;

  // Frame streaming state
  let showcaseBusy = false;
  let overheadBusy = false;
  let wristBusy = false;
  let lastShowcaseUrl = "";
  let lastWristLUrl = "";
  let lastWristRUrl = "";
  let lastOverheadImg = new Image();
  let overheadReady = false;
  let frameTick = 0;

  // Drag perturbation state
  const dragOv = { active: false, startPx: null, curPx: null, startXY: null, curXY: null, lastSent: 0, letter: "" };
  const dragSc = { active: false, startPx: null, curPx: null, startNorm: null, curNorm: null, lastSent: 0, letter: "" };

  function showToast(msg, kind = "") {
    const el = $("#toast");
    el.textContent = msg;
    el.className = "toast show" + (kind ? ` ${kind}` : "");
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => el.classList.remove("show"), 2600);
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  function pct(r, digits = 1) {
    const v = Number(r || 0) * 100;
    return Math.abs(v - Math.round(v)) < 0.05 ? `${Math.round(v)}%` : `${v.toFixed(digits)}%`;
  }

  function parseQueueInput(raw) {
    const s = String(raw || "").replace(/→|->|>/g, ",");
    const parts = s.split(/[,，|;/\s]+/);
    const out = [];
    for (const p of parts) {
      const w = p.replace(/[^A-Za-z]/g, "").toUpperCase();
      if (w.length >= 2 && w.length <= 9) out.push(w);
    }
    return out.slice(0, 6);
  }

  function applyLanguage(nextLang, persist = true) {
    lang = nextLang === "zh" ? "zh" : "en";
    if (persist) {
      try {
        localStorage.setItem("hj_lang", lang);
      } catch {
        /* ignore */
      }
    }
    document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
    document.title = t("pageTitle");

    $$(".lang-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.lang === lang);
    });

    $$("[data-i18n]").forEach((el) => {
      const k = el.dataset.i18n;
      const val = t(k);
      if (typeof val === "string") el.textContent = val;
    });
    $$("[data-i18n-placeholder]").forEach((el) => {
      el.setAttribute("placeholder", t(el.dataset.i18nPlaceholder));
    });
    $$("[data-i18n-aria]").forEach((el) => {
      el.setAttribute("aria-label", t(el.dataset.i18nAria));
    });
    $$("[data-i18n-alt]").forEach((el) => {
      el.setAttribute("alt", t(el.dataset.i18nAlt));
    });

    // Update dynamic sections
    buildJointMeters();
    if (state) renderTelemetry(state);
    else {
      $("#btnPause").textContent = t("actPause");
      $("#liveStatusChip").textContent = t("statusRunning");
      $("#degradeBadge").textContent = t("stateClean");
      $("#gripForceTag").textContent = t("gripForce", "0.0", "0.0");
    }
    if (meta) {
      renderCodeSwitch();
      renderVideos();
      renderBenchmarks();
    }
    if (lastCodeData) renderCodeHeader(lastCodeData);
    updateDecodeStatusText();
    if (lastRecording && !$("#recPreviewBox").hidden) {
      $("#recPreviewTitle").textContent = t("previewTitle", lastRecording.size_mb);
    }
  }

  function updateDecodeStatusText() {
    const el = $("#decodeStatus");
    if (!el) return;
    if (brainDecodeState === "idle") el.textContent = t("decodeIdle");
    else if (brainDecodeState === "working") el.textContent = t("decodeWorking");
    else if (brainDecodeState === "instant") el.textContent = t("decodeDoneInstant", brainDecodeMs);
    else if (brainDecodeState === "anim" && brain511) el.textContent = t("decodeDoneAnim", brain511.total_bytes, brainDecodeMs);
  }

  function localizeServerError(rawMsg) {
    const msg = String(rawMsg || "");
    if (lang === "zh") return msg || t("toastCmdErr");
    if (msg.includes("附近没有可抓取木块")) return "Drag directly on a block";
    if (msg.includes("点击位置不在桌面平面内")) return "Click inside the table area";
    if (msg.includes("桌面无木块")) return "No blocks on the desk";
    if (msg.includes("未找到 ffmpeg")) return "ffmpeg is unavailable on this system";
    if (msg.includes("当前未在录制")) return "No active recording";
    if (msg.includes("物理线程处理超时")) return "Simulation thread timed out";
    if (/[\u4e00-\u9fff]/.test(msg)) return t("toastCmdErr");
    return msg || t("toastCmdErr");
  }

  async function postCommand(payload) {
    const resp = await fetch("/api/command", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok || !data.ok) {
      throw new Error(localizeServerError(data.error));
    }
    if (data.state) renderTelemetry(data.state);
    return data;
  }

  /* ── 14-Joint Visual Rhythm Bars ───────────────────────────── */
  function buildJointMeters() {
    const build = (container, prefix, cls) => {
      const labels = ["J1", "J2", "J3", "J4", "J5", "J6", t("gripLabel")];
      container.innerHTML = labels
        .map(
          (lb, i) => `
          <div class="j-row">
            <span class="j-name">${escapeHtml(lb)}</span>
            <div class="j-track">
              ${i < 6 ? '<div class="j-center"></div>' : ""}
              <div class="j-fill ${cls}" id="${prefix}_bar_${i}"></div>
            </div>
          </div>`
        )
        .join("");
    };
    build($("#leftJoints"), "l", "left");
    build($("#rightJoints"), "r", "right");
  }

  function updateJointBar(prefix, i, value) {
    const bar = $(`#${prefix}_bar_${i}`);
    if (!bar) return;
    if (i === 6) {
      const frac = Math.max(0.03, Math.min(1, value / 0.036));
      bar.style.left = "0%";
      bar.style.width = `${(frac * 100).toFixed(1)}%`;
    } else {
      const frac = Math.max(-1, Math.min(1, value / 3.15));
      if (frac >= 0) {
        bar.style.left = "50%";
        bar.style.width = `${Math.max(1.5, frac * 50).toFixed(1)}%`;
      } else {
        const w = Math.max(1.5, Math.abs(frac) * 50);
        bar.style.left = `${(50 - w).toFixed(1)}%`;
        bar.style.width = `${w.toFixed(1)}%`;
      }
    }
  }

  /* ── Top Navigation Switcher ───────────────────────────────── */
  function bindTabs() {
    $$(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        activeTab = target;
        $$(".nav-tab").forEach((b) => {
          const on = b.dataset.tab === target;
          b.classList.toggle("active", on);
          b.setAttribute("aria-selected", on ? "true" : "false");
        });
        $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));
        if (target === "code") {
          ensureCodeLoaded(activeCodeKey);
          ensureBrain511Loaded();
        } else if (target === "bench" || target === "videos") {
          refreshMeta();
        }
      });
    });

    $$(".lang-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        applyLanguage(btn.dataset.lang, true);
      });
    });
  }

  /* ── Metadata Loading ──────────────────────────────────────── */
  async function refreshMeta() {
    try {
      const resp = await fetch("/api/meta", { cache: "no-store" });
      meta = await resp.json();
      renderCodeSwitch();
      renderBenchmarks();
      renderVideos();
      if (!lastRecording && Array.isArray(meta.user_recordings) && meta.user_recordings.length > 0) {
        lastRecording = meta.user_recordings[0];
        updateRecordingDownloadUI();
      }
    } catch (err) {
      showToast(t("toastMetaErr", err.message));
    }
  }

  function updateRecordingDownloadUI() {
    const dl = $("#btnDownloadRec");
    const pv = $("#btnPreviewRec");
    if (lastRecording && lastRecording.url) {
      dl.href = lastRecording.url;
      dl.setAttribute("download", lastRecording.filename || "recording.mp4");
      dl.hidden = false;
      pv.hidden = false;
    } else {
      dl.hidden = true;
      pv.hidden = true;
    }
  }

  function updateDegradationReadouts(noise, brightPct, blur) {
    $("#valNoise").textContent = Number(noise).toFixed(1);
    $("#valBright").textContent = `${Math.round(Number(brightPct))}%`;
    $("#valBlur").textContent = Number(blur).toFixed(2);
    const active = Number(noise) > 0.05 || Number(brightPct) < 99.5 || Number(blur) > 0.01;
    const badge = $("#degradeBadge");
    badge.className = active ? "env-state active" : "env-state";
    badge.textContent = active ? t("stateActive") : t("stateClean");
  }

  function pushDegradation(immediate = false) {
    const noise_std = parseFloat($("#slNoise").value);
    const brightness = parseFloat($("#slBright").value) / 100.0;
    const blur_sigma = parseFloat($("#slBlur").value);
    updateDegradationReadouts(noise_std, brightness * 100, blur_sigma);
    clearTimeout(degSendTimer);
    const send = () => {
      postCommand({ cmd: "set_degradation", noise_std, brightness, blur_sigma }).catch((err) => showToast(err.message));
    };
    if (immediate) send();
    else degSendTimer = setTimeout(send, 85);
  }

  /* ── Controls Binding ──────────────────────────────────────── */
  function bindControls() {
    $("#btnVerSimple").addEventListener("click", async () => {
      try {
        await postCommand({ cmd: "switch_mode", mode: "color_3kb", word: "JEPA" });
        $("#wordInput").value = "JEPA";
        showToast(t("toastSimple"), "ok");
      } catch (err) {
        showToast(err.message);
      }
    });

    $("#btnVerGeneral").addEventListener("click", async () => {
      try {
        const mode = lastGeneralMode || "general_s1";
        const qWords = parseQueueInput($("#wordInput").value);
        const word = mode === "general_s3" && qWords.length ? qWords.join(", ") : "JEPA";
        await postCommand({ cmd: "switch_mode", mode, word });
        showToast(t("toastGeneral"), "ok");
      } catch (err) {
        showToast(err.message);
      }
    });

    $$("#generalTaskPills .task-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const mode = btn.dataset.mode;
        lastGeneralMode = mode;
        try {
          const qWords = parseQueueInput($("#wordInput").value);
          const word = mode === "general_s3" ? (qWords.length ? qWords.join(", ") : "TRINKLE") : "JEPA";
          await postCommand({ cmd: "switch_mode", mode, word });
          showToast(btn.textContent.trim());
        } catch (err) {
          showToast(err.message);
        }
      });
    });

    $("#wordForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const words = parseQueueInput($("#wordInput").value);
      if (words.length === 0) {
        showToast(t("toastWordErr"));
        return;
      }
      $("#wordInput").value = words.join(", ");
      try {
        if (words.length > 1) {
          lastGeneralMode = "general_s3";
          await postCommand({ cmd: "start_queue", queue: words });
          showToast(t("toastQueueStart", words.join(" → ")), "ok");
        } else {
          const w = words[0];
          const mode = w === "JEPA" && state && state.mode === "color_3kb" ? "color_3kb" : "general_s3";
          if (mode === "general_s3") lastGeneralMode = mode;
          await postCommand({ cmd: "reset", mode, word: w });
          showToast(t("toastSpellStart", w), "ok");
        }
      } catch (err) {
        showToast(err.message);
      }
    });

    $$(".preset-chip").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const words = parseQueueInput(btn.dataset.preset || "JEPA");
        $("#wordInput").value = words.join(", ");
        try {
          if (words.length > 1) {
            lastGeneralMode = "general_s3";
            await postCommand({ cmd: "start_queue", queue: words });
            showToast(t("toastQueueStart", words.join(" → ")), "ok");
          } else {
            const w = words[0];
            const mode = w === "JEPA" && state && state.mode === "color_3kb" ? "color_3kb" : "general_s3";
            if (mode === "general_s3") lastGeneralMode = mode;
            await postCommand({ cmd: "reset", mode, word: w });
            showToast(t("toastSpellStart", w), "ok");
          }
        } catch (err) {
          showToast(err.message);
        }
      });
    });

    $("#btnPerturbRand").addEventListener("click", async () => {
      try {
        const res = await postCommand({ cmd: "perturb_random" });
        showToast(t("toastPerturbed", res.letter || ""));
      } catch (err) {
        showToast(err.message);
      }
    });

    $("#btnReset").addEventListener("click", async () => {
      try {
        const qWords = state && state.queue && state.queue.words ? state.queue.words : [state ? state.word : "JEPA"];
        const mode = state ? state.mode : "general_s1";
        await postCommand({ cmd: "reset", mode, queue: qWords });
        showToast(t("toastReset"));
      } catch (err) {
        showToast(err.message);
      }
    });

    $("#btnPause").addEventListener("click", async () => {
      try {
        await postCommand({ cmd: "toggle_pause" });
      } catch (err) {
        showToast(err.message);
      }
    });

    $("#btnSpeed").addEventListener("click", async () => {
      const next = state && state.speed >= 2 ? 1 : 2;
      try {
        await postCommand({ cmd: "set_speed", speed: next });
      } catch (err) {
        showToast(err.message);
      }
    });

    $$("#cameraPills .cam-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        try {
          await postCommand({ cmd: "set_camera", camera: btn.dataset.cam });
          pullShowcaseFrame();
        } catch (err) {
          showToast(err.message);
        }
      });
    });

    $("#btnToggleAiOverlay").addEventListener("click", async () => {
      aiOverlayOn = !aiOverlayOn;
      drawOverheadCanvas();
      try {
        await postCommand({ cmd: "set_ai_overlay", enabled: aiOverlayOn });
      } catch {
        /* local toggle fallback */
      }
    });

    $$("#colorModeGroup .seg-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const cm = btn.dataset.colorMode;
        try {
          await postCommand({ cmd: "set_color_mode", color_mode: cm });
          showToast(cm === "random_pastel" ? t("toastPastel") : t("toastMaple"));
        } catch (err) {
          showToast(err.message);
        }
      });
    });

    $$("#clutterGroup .seg-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const tight = btn.dataset.tight === "1";
        try {
          await postCommand({ cmd: "set_tight_clutter", tight_clutter: tight });
          showToast(tight ? t("toastTight") : t("toastNormal"));
        } catch (err) {
          showToast(err.message);
        }
      });
    });

    ["#slNoise", "#slBright", "#slBlur"].forEach((sel) => {
      const el = $(sel);
      el.addEventListener("pointerdown", () => { sliderDragging = true; });
      el.addEventListener("pointerup", () => { sliderDragging = false; });
      el.addEventListener("input", () => pushDegradation(false));
      el.addEventListener("change", () => { sliderDragging = false; pushDegradation(true); });
    });

    $("#btnDegExtreme").addEventListener("click", () => {
      $("#slNoise").value = "12";
      $("#slBright").value = "68";
      $("#slBlur").value = "0.8";
      pushDegradation(true);
      showToast(t("toastHarsh"));
    });

    $("#btnDegClear").addEventListener("click", () => {
      $("#slNoise").value = "0";
      $("#slBright").value = "100";
      $("#slBlur").value = "0";
      pushDegradation(true);
      showToast(t("toastClean"), "ok");
    });

    $("#btnRecord").addEventListener("click", async () => {
      const isRec = Boolean(state && state.recording && state.recording.active);
      try {
        if (!isRec) {
          await postCommand({ cmd: "record_start" });
          showToast(t("toastRecStart"));
        } else {
          $("#btnRecord").disabled = true;
          $("#btnRecord").textContent = t("recSaving");
          const res = await postCommand({ cmd: "record_stop" });
          $("#btnRecord").disabled = false;
          if (res.recording) {
            lastRecording = res.recording;
            updateRecordingDownloadUI();
            showToast(t("toastRecDone", res.recording.duration_s), "ok");
          }
        }
      } catch (err) {
        $("#btnRecord").disabled = false;
        showToast(err.message);
      }
    });

    $("#btnPreviewRec").addEventListener("click", () => {
      if (!lastRecording) return;
      const box = $("#recPreviewBox");
      const vid = $("#recPreviewVideo");
      const src = `${lastRecording.inline_url || lastRecording.url + "?inline=1"}&t=${Date.now()}`;
      $("#recPreviewTitle").textContent = t("previewTitle", lastRecording.size_mb);
      vid.src = src;
      box.hidden = false;
      vid.play().catch(() => {});
    });

    $("#btnClosePreview").addEventListener("click", () => {
      $("#recPreviewVideo").pause();
      $("#recPreviewBox").hidden = true;
    });

    $("#btnRefreshBench").addEventListener("click", async () => {
      await refreshMeta();
      showToast(t("toastRefreshed"), "ok");
    });

    $("#btnRefreshVideos").addEventListener("click", async () => {
      await refreshMeta();
      showToast(t("toastVidRefreshed"), "ok");
    });

    $("#btnCopyCode").addEventListener("click", async () => {
      if (!lastCodeData || !lastCodeData.source) return;
      try {
        await navigator.clipboard.writeText(lastCodeData.source);
        showToast(t("copiedOk"), "ok");
      } catch {
        showToast(t("copyFail"));
      }
    });

    $("#btnDecode511").addEventListener("click", () => runBrain511Decode(true));
    $("#btnDecodeInstant").addEventListener("click", () => runBrain511Decode(false));
  }

  /* ── Telemetry Rendering ───────────────────────────────────── */
  function renderTelemetry(st) {
    state = st;
    const isSimple = st.mode === "color_3kb";
    if (!isSimple) lastGeneralMode = st.mode;

    $("#btnVerSimple").classList.toggle("active", isSimple);
    $("#btnVerGeneral").classList.toggle("active", !isSimple);

    const taskPills = $("#generalTaskPills");
    taskPills.hidden = isSimple;
    if (!isSimple) {
      $$("#generalTaskPills .task-btn").forEach((b) => {
        b.classList.toggle("active", b.dataset.mode === st.mode);
      });
    }

    const styleGroup = $("#envStyleGroup");
    const gapGroup = $("#envGapGroup");
    if (styleGroup) {
      styleGroup.classList.toggle("is-disabled", isSimple);
      styleGroup.title = isSimple ? t("envGeneralOnly") : "";
    }
    if (gapGroup) {
      gapGroup.classList.toggle("is-disabled", isSimple);
      gapGroup.title = isSimple ? t("envGeneralOnly") : "";
    }
    $$("#colorModeGroup .seg-btn").forEach((b) => {
      b.classList.toggle("active", !isSimple && b.dataset.colorMode === (st.color_mode || "maple"));
      b.disabled = isSimple;
    });
    $$("#clutterGroup .seg-btn").forEach((b) => {
      b.classList.toggle("active", !isSimple && (b.dataset.tight === "1") === Boolean(st.tight_clutter));
      b.disabled = isSimple;
    });

    $$("#cameraPills .cam-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.cam === (st.active_camera || "showcase"));
    });

    const chip = $("#liveStatusChip");
    if (st.perturb_active) {
      chip.className = "status-chip perturb";
      chip.textContent = t("statusPerturb");
    } else if (st.paused) {
      chip.className = "status-chip paused";
      chip.textContent = t("statusPaused");
    } else if (st.success) {
      chip.className = "status-chip done";
      chip.textContent = t("statusDone");
    } else {
      chip.className = "status-chip";
      chip.textContent = t("statusRunning");
    }

    const rec = st.recording || {};
    const btnRec = $("#btnRecord");
    if (rec.active) {
      btnRec.classList.add("recording");
      const sec = Number(rec.elapsed_s || 0).toFixed(1).padStart(4, "0");
      btnRec.textContent = t("recStop", sec);
    } else {
      btnRec.classList.remove("recording");
      btnRec.textContent = t("recStart");
      if (rec.last_recording && (!lastRecording || lastRecording.filename !== rec.last_recording.filename)) {
        lastRecording = rec.last_recording;
        updateRecordingDownloadUI();
      }
    }

    $("#btnPause").textContent = st.paused ? t("actResume") : t("actPause");
    $("#btnSpeed").textContent = st.speed >= 2 ? "1×" : "2×";

    if (typeof st.ai_overlay_on === "boolean") aiOverlayOn = st.ai_overlay_on;
    const aiBtn = $("#btnToggleAiOverlay");
    aiBtn.classList.toggle("on", aiOverlayOn);
    aiBtn.setAttribute("aria-pressed", aiOverlayOn ? "true" : "false");

    if (!sliderDragging && st.degradation) {
      const ns = Number(st.degradation.noise_std || 0);
      const bp = Math.round(Number(st.degradation.brightness ?? 1) * 100);
      const bl = Number(st.degradation.blur_sigma || 0);
      $("#slNoise").value = String(ns);
      $("#slBright").value = String(bp);
      $("#slBlur").value = String(bl);
      updateDegradationReadouts(ns, bp, bl);
    }

    const qBox = $("#queueStatusRow");
    const q = st.queue || {};
    const qWords = Array.isArray(q.words) ? q.words : [];
    const qIdx = Number(q.index || 0);
    if (qWords.length > 1) {
      qBox.hidden = false;
      const sig = `${qWords.join(",")}|${qIdx}|${st.success ? 1 : 0}`;
      if (qBox.dataset.sig !== sig) {
        qBox.dataset.sig = sig;
        qBox.innerHTML = qWords
          .map((w, i) => {
            const done = i < qIdx || (i === qIdx && st.success);
            const active = i === qIdx && !done;
            const cls = done ? "done" : active ? "active" : "";
            return `<span class="q-chip ${cls}">${escapeHtml(w)}</span>`;
          })
          .join('<span class="q-arrow">→</span>');
      }
    } else {
      qBox.hidden = true;
      qBox.dataset.sig = "";
    }

    const fwOk = st.firewall && st.firewall.active && (!st.firewall.ast_violations || st.firewall.ast_violations.length === 0);
    const badge = $("#firewallBadge");
    badge.classList.toggle("alert", !fwOk);
    badge.innerHTML = `<span class="status-dot" aria-hidden="true"></span><span>${escapeHtml(fwOk ? t("visionOnly") : t("visionAlert"))}</span>`;

    const pillsEl = $("#slotPills");
    const desired = st.slots.map((s) => `${s.letter}:${s.ok ? 1 : 0}`).join(",");
    if (pillsEl.dataset.sig !== desired) {
      pillsEl.dataset.sig = desired;
      pillsEl.innerHTML = st.slots
        .map((s) => `<span class="slot-pill ${s.ok ? "ok" : ""}">${escapeHtml(s.letter)}</span>`)
        .join("");
    }

    const bn = $("#vpBanner");
    if (st.perturb_active) {
      bn.className = "vp-banner perturb";
      bn.textContent = t("bannerPerturb");
    } else if (st.queue_transition_text && qIdx + 1 < qWords.length) {
      bn.className = "vp-banner queue-next";
      bn.textContent = t("bannerQueueNext", st.word, qWords[qIdx + 1]);
    } else if (st.success) {
      bn.className = "vp-banner solved";
      bn.textContent = t("bannerSolved", st.word);
    } else {
      bn.className = "vp-banner";
      bn.textContent = "";
    }

    if (Array.isArray(st.qpos) && st.qpos.length === 14) {
      for (let i = 0; i < 7; i++) {
        updateJointBar("l", i, st.qpos[i]);
        updateJointBar("r", i, st.qpos[7 + i]);
      }
    }
    if (Array.isArray(st.grip_force) && st.grip_force.length === 2) {
      $("#gripForceTag").textContent = t("gripForce", st.grip_force[0].toFixed(1), st.grip_force[1].toFixed(1));
    }

    drawOverheadCanvas();
    drawShowcaseOverlay();
  }

  /* ── Overhead Drag Canvas + Crisp AI Vision Overlay ────────── */
  function ovClientToUV(e) {
    const cv = $("#overheadCanvas");
    const rect = cv.getBoundingClientRect();
    const u = ((e.clientX - rect.left) / rect.width) * 320.0;
    const v = ((e.clientY - rect.top) / rect.height) * 240.0;
    return { u, v, x: (u - 159.5) * OVERHEAD_MPP, y: (119.5 - v) * OVERHEAD_MPP };
  }

  function drawOverheadCanvas() {
    const cv = $("#overheadCanvas");
    const ctx = cv.getContext("2d");
    if (overheadReady) ctx.drawImage(lastOverheadImg, 0, 0, OV_W, OV_H);
    else {
      ctx.fillStyle = "#0a0d12";
      ctx.fillRect(0, 0, OV_W, OV_H);
    }

    if (!aiOverlayOn && state && Array.isArray(state.blocks_ui)) {
      for (const b of state.blocks_ui) {
        if (!b.is_target) continue;
        ctx.beginPath();
        ctx.arc(b.u * OV_SX, b.v * OV_SY, 16, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(240, 218, 176, 0.38)";
        ctx.lineWidth = 1.5;
        ctx.stroke();
      }
    }

    if (aiOverlayOn && state && state.vision_overlay) {
      const vo = state.vision_overlay;
      if (Array.isArray(state.slots)) {
        for (const s of state.slots) {
          if (typeof s.u !== "number" || typeof s.v !== "number") continue;
          ctx.save();
          ctx.strokeStyle = s.ok ? "rgba(52, 211, 153, 0.85)" : "rgba(240, 218, 176, 0.48)";
          ctx.lineWidth = 1.5;
          ctx.setLineDash([4, 3]);
          ctx.strokeRect(s.u * OV_SX - 16, s.v * OV_SY - 16, 32, 32);
          ctx.restore();
        }
      }
      if (Array.isArray(vo.arms)) {
        for (const arm of vo.arms) {
          const col = arm.arm === 0 ? "#38bdf8" : "#fb923c";
          const px = arm.pick_u * OV_SX;
          const py = arm.pick_v * OV_SY;
          const dx = arm.dest_u * OV_SX;
          const dy = arm.dest_v * OV_SY;
          ctx.save();
          ctx.strokeStyle = col;
          ctx.lineWidth = 2.5;
          ctx.setLineDash([7, 4]);
          ctx.beginPath();
          ctx.moveTo(px, py);
          ctx.lineTo(dx, dy);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.beginPath();
          ctx.arc(px, py, 19, 0, Math.PI * 2);
          ctx.stroke();
          ctx.beginPath();
          ctx.arc(dx, dy, 8, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();
        }
      }
      if (Array.isArray(vo.tracks)) {
        for (const tr of vo.tracks) {
          const u = Number(tr.u) * OV_SX;
          const v = Number(tr.v) * OV_SY;
          const yaw = Number(tr.yaw || 0);
          const col = tr.occluded ? "#94a3b8" : tr.verified ? "#34d399" : tr.is_target ? "#38bdf8" : "#fbbf24";
          ctx.save();
          ctx.translate(u, v);
          ctx.rotate(-yaw);
          ctx.strokeStyle = col;
          ctx.lineWidth = tr.is_target ? 2.2 : 1.5;
          if (tr.occluded) ctx.setLineDash([3, 3]);
          ctx.strokeRect(-16, -16, 32, 32);
          ctx.setLineDash([]);
          ctx.beginPath();
          ctx.moveTo(0, 0);
          ctx.lineTo(18, 0);
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 2;
          ctx.stroke();
          ctx.restore();
          if (tr.is_target || tr.verified) {
            ctx.save();
            ctx.font = "700 14px Consolas, ui-monospace, monospace";
            const bw = 22;
            const bh = 18;
            const bx = Math.max(2, Math.min(OV_W - bw - 2, u - bw / 2));
            const by = v - 36 < 2 ? v + 18 : v - 36;
            ctx.fillStyle = "rgba(10, 13, 18, 0.9)";
            ctx.strokeStyle = col;
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.roundRect(bx, by, bw, bh, 4);
            ctx.fill();
            ctx.stroke();
            ctx.fillStyle = "#f1f5f9";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(String(tr.letter), bx + bw / 2, by + bh / 2 + 0.5);
            ctx.restore();
          }
        }
      }
    }

    if (dragOv.active && dragOv.startPx && dragOv.curPx) {
      ctx.save();
      ctx.strokeStyle = "#fbbf24";
      ctx.lineWidth = 3;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(dragOv.startPx.u * OV_SX, dragOv.startPx.v * OV_SY);
      ctx.lineTo(dragOv.curPx.u * OV_SX, dragOv.curPx.v * OV_SY);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#fbbf24";
      ctx.beginPath();
      ctx.arc(dragOv.curPx.u * OV_SX, dragOv.curPx.v * OV_SY, 8, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.restore();
    }
  }

  function bindOverheadDrag() {
    const cv = $("#overheadCanvas");
    cv.addEventListener("pointerdown", async (e) => {
      e.preventDefault();
      cv.setPointerCapture(e.pointerId);
      const pt = ovClientToUV(e);
      dragOv.active = true;
      dragOv.startPx = pt;
      dragOv.curPx = pt;
      dragOv.startXY = [pt.x, pt.y];
      dragOv.curXY = [pt.x, pt.y];
      dragOv.lastSent = performance.now();
      drawOverheadCanvas();
      try {
        const res = await postCommand({ cmd: "perturb_drag", phase: "start", start_xy: [pt.x, pt.y], target_xy: [pt.x, pt.y] });
        dragOv.letter = res.letter || "";
      } catch (err) {
        dragOv.active = false;
        showToast(err.message);
        drawOverheadCanvas();
      }
    });

    cv.addEventListener("pointermove", (e) => {
      if (!dragOv.active) return;
      const pt = ovClientToUV(e);
      dragOv.curPx = pt;
      dragOv.curXY = [pt.x, pt.y];
      drawOverheadCanvas();
      const now = performance.now();
      if (now - dragOv.lastSent > 65) {
        dragOv.lastSent = now;
        postCommand({ cmd: "perturb_drag", phase: "move", start_xy: dragOv.startXY, target_xy: dragOv.curXY }).catch(() => {});
      }
    });

    const endDrag = (e) => {
      if (!dragOv.active) return;
      const pt = ovClientToUV(e);
      dragOv.active = false;
      postCommand({ cmd: "perturb_drag", phase: "end", start_xy: dragOv.startXY, target_xy: [pt.x, pt.y] }).catch(() => {});
      drawOverheadCanvas();
    };
    cv.addEventListener("pointerup", endDrag);
    cv.addEventListener("pointercancel", endDrag);
  }

  /* ── Direct 3D Showcase Drag Overlay ───────────────────────── */
  function showcaseEventToNorm(e) {
    const stage = $("#showcaseStage");
    const rect = stage.getBoundingClientRect();
    const rx = (e.clientX - rect.left) / rect.width;
    const ry = (e.clientY - rect.top) / rect.height;
    return { rx, ry, nx: rx * 2.0 - 1.0, ny: 1.0 - ry * 2.0, w: rect.width, h: rect.height };
  }

  function drawShowcaseOverlay() {
    const cv = $("#showcaseOverlay");
    const stage = $("#showcaseStage");
    const rect = stage.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;
    if (cv.width !== Math.round(rect.width) || cv.height !== Math.round(rect.height)) {
      cv.width = Math.round(rect.width);
      cv.height = Math.round(rect.height);
    }
    const ctx = cv.getContext("2d");
    ctx.clearRect(0, 0, cv.width, cv.height);
    if (!dragSc.active || !dragSc.startPx || !dragSc.curPx) return;

    const x0 = dragSc.startPx.rx * cv.width;
    const y0 = dragSc.startPx.ry * cv.height;
    const x1 = dragSc.curPx.rx * cv.width;
    const y1 = dragSc.curPx.ry * cv.height;

    ctx.save();
    ctx.strokeStyle = "#fbbf24";
    ctx.lineWidth = 3;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.arc(x1, y1, 14, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(251, 191, 36, 0.25)";
    ctx.fill();
    ctx.strokeStyle = "#fef3c7";
    ctx.lineWidth = 2;
    ctx.stroke();
    if (dragSc.letter) {
      ctx.font = "700 14px system-ui, sans-serif";
      ctx.fillStyle = "#fff";
      ctx.textAlign = "center";
      ctx.fillText(t("dragLabel", dragSc.letter), x1, y1 - 22);
    }
    ctx.restore();
  }

  function bindShowcaseDrag() {
    const stage = $("#showcaseStage");
    stage.addEventListener("pointerdown", async (e) => {
      if (e.button !== 0 || e.target.closest(".vp-hud")) return;
      e.preventDefault();
      stage.setPointerCapture(e.pointerId);
      const pt = showcaseEventToNorm(e);
      dragSc.active = true;
      dragSc.startPx = pt;
      dragSc.curPx = pt;
      dragSc.startNorm = [pt.nx, pt.ny];
      dragSc.curNorm = [pt.nx, pt.ny];
      dragSc.lastSent = performance.now();
      stage.classList.add("dragging");
      drawShowcaseOverlay();
      try {
        const res = await postCommand({ cmd: "perturb_drag", phase: "start", showcase_start_norm: dragSc.startNorm, showcase_target_norm: dragSc.curNorm });
        dragSc.letter = res.letter || "";
        drawShowcaseOverlay();
      } catch (err) {
        dragSc.active = false;
        stage.classList.remove("dragging");
        drawShowcaseOverlay();
        showToast(err.message);
      }
    });

    stage.addEventListener("pointermove", (e) => {
      if (!dragSc.active) return;
      const pt = showcaseEventToNorm(e);
      dragSc.curPx = pt;
      dragSc.curNorm = [pt.nx, pt.ny];
      drawShowcaseOverlay();
      const now = performance.now();
      if (now - dragSc.lastSent > 65) {
        dragSc.lastSent = now;
        postCommand({ cmd: "perturb_drag", phase: "move", showcase_start_norm: dragSc.startNorm, showcase_target_norm: dragSc.curNorm }).catch(() => {});
      }
    });

    const endSc = (e) => {
      if (!dragSc.active) return;
      const pt = showcaseEventToNorm(e);
      dragSc.active = false;
      stage.classList.remove("dragging");
      postCommand({ cmd: "perturb_drag", phase: "end", showcase_start_norm: dragSc.startNorm, showcase_target_norm: [pt.nx, pt.ny] }).catch(() => {});
      drawShowcaseOverlay();
    };
    stage.addEventListener("pointerup", endSc);
    stage.addEventListener("pointercancel", endSc);
  }

  /* ── Frame & Telemetry Loop ────────────────────────────────── */
  async function pullShowcaseFrame() {
    if (showcaseBusy || activeTab !== "live") return;
    showcaseBusy = true;
    try {
      const resp = await fetch(`/frame/showcase.jpg?t=${Date.now()}`, { cache: "no-store" });
      if (resp.ok) {
        const blob = await resp.blob();
        if (blob.size > 100) {
          const url = URL.createObjectURL(blob);
          $("#showcaseImg").src = url;
          if (lastShowcaseUrl) URL.revokeObjectURL(lastShowcaseUrl);
          lastShowcaseUrl = url;
        }
      }
    } catch {
      /* ignore */
    } finally {
      showcaseBusy = false;
    }
  }

  async function pullOverheadFrame() {
    if (overheadBusy || activeTab !== "live") return;
    overheadBusy = true;
    try {
      const resp = await fetch(`/frame/overhead.jpg?t=${Date.now()}`, { cache: "no-store" });
      if (resp.ok) {
        const blob = await resp.blob();
        if (blob.size > 100) {
          const url = URL.createObjectURL(blob);
          const next = new Image();
          next.onload = () => {
            lastOverheadImg = next;
            overheadReady = true;
            drawOverheadCanvas();
            URL.revokeObjectURL(url);
          };
          next.onerror = () => URL.revokeObjectURL(url);
          next.src = url;
        }
      }
    } catch {
      /* ignore */
    } finally {
      overheadBusy = false;
    }
  }

  async function pullWristFrames() {
    if (wristBusy || activeTab !== "live") return;
    wristBusy = true;
    try {
      const [rl, rr] = await Promise.all([
        fetch(`/frame/wrist_l.jpg?t=${Date.now()}`, { cache: "no-store" }),
        fetch(`/frame/wrist_r.jpg?t=${Date.now()}`, { cache: "no-store" }),
      ]);
      if (rl.ok) {
        const bl = await rl.blob();
        if (bl.size > 50) {
          const u = URL.createObjectURL(bl);
          $("#wristLImg").src = u;
          if (lastWristLUrl) URL.revokeObjectURL(lastWristLUrl);
          lastWristLUrl = u;
        }
      }
      if (rr.ok) {
        const br = await rr.blob();
        if (br.size > 50) {
          const u = URL.createObjectURL(br);
          $("#wristRImg").src = u;
          if (lastWristRUrl) URL.revokeObjectURL(lastWristRUrl);
          lastWristRUrl = u;
        }
      }
    } catch {
      /* ignore */
    } finally {
      wristBusy = false;
    }
  }

  async function pollState() {
    try {
      const resp = await fetch("/api/state", { cache: "no-store" });
      if (resp.ok) renderTelemetry(await resp.json());
    } catch {
      /* ignore */
    }
  }

  function startLoops() {
    setInterval(() => {
      if (activeTab !== "live") return;
      frameTick++;
      pullShowcaseFrame();
      if (frameTick % 2 === 0) {
        pullOverheadFrame();
        pullWristFrames();
        pollState();
      }
    }, 55);
  }

  /* ── View 2: Demo Videos (2-Card Cinema) ───────────────────── */
  function renderVideos() {
    if (!meta || !Array.isArray(meta.videos)) return;
    $("#videoGrid").innerHTML = meta.videos
      .map((v) => {
        const isSimple = v.key === "color_3kb";
        const title = isSimple ? t("videoSimpleTitle") : t("videoGenTitle");
        const sub = isSimple ? t("videoSimpleSub") : t("videoGenSub");
        const stats = isSimple ? t("videoSimpleStats") : t("videoGenStats");
        const pills = stats
          .map(([k, val]) => `<span class="stat-pill">${escapeHtml(k)} <strong>${escapeHtml(val)}</strong></span>`)
          .join("");
        return `
        <article class="card video-card">
          <div>
            <h3 class="video-card-title">${escapeHtml(title)}</h3>
            <p class="video-card-sub">${escapeHtml(sub)}</p>
          </div>
          ${
            v.available
              ? `<video class="video-player" controls preload="metadata" src="${escapeHtml(v.url)}?v=${v.mtime}"></video>`
              : `<div class="video-player" style="display:grid;place-items:center;color:var(--ink-muted)">${escapeHtml(t("videoMissing"))}</div>`
          }
          <div class="stat-pill-row">${pills}</div>
        </article>`;
      })
      .join("");
  }

  /* ── View 3: Algorithm Source (ONLY 2 3D Versions) + 511 B ─── */
  function renderCodeSwitch() {
    if (!meta || !Array.isArray(meta.code_catalog)) return;
    const box = $("#codeVersionSwitch");
    box.innerHTML = meta.code_catalog
      .map(
        (c) => `
        <button type="button" class="ver-btn ${c.key === activeCodeKey ? "active" : ""}" data-code-key="${escapeHtml(c.key)}">
          ${escapeHtml(c.key === "color_3kb" ? t("verSimpleCode") : t("verGeneralCode"))}
        </button>`
      )
      .join("");
    box.querySelectorAll(".ver-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeCodeKey = btn.dataset.codeKey;
        box.querySelectorAll(".ver-btn").forEach((b) => b.classList.toggle("active", b.dataset.codeKey === activeCodeKey));
        ensureCodeLoaded(activeCodeKey);
      });
    });
  }

  function renderCodeHeader(data) {
    $("#codeTitle").textContent = data.key === "color_3kb" ? t("codeTitleSimple") : t("codeTitleGeneral");
    $("#codeByteBadge").textContent = data.model_bytes
      ? `${data.code_bytes.toLocaleString()} B + ${data.model_bytes} B`
      : `${data.code_bytes.toLocaleString()} B`;
    const vCount = Array.isArray(data.ast_violations) ? data.ast_violations.length : 0;
    const ab = $("#codeAuditBadge");
    ab.textContent = vCount === 0 ? t("zeroViolations") : t("violationsCount", vCount);
    ab.style.color = vCount === 0 ? "#6ee7b7" : "#fca5a5";
  }

  async function ensureCodeLoaded(key) {
    $("#codeViewer").textContent = t("codeLoading");
    try {
      const resp = await fetch(`/api/code?key=${encodeURIComponent(key)}`, { cache: "no-store" });
      const data = await resp.json();
      if (!data.ok) throw new Error(data.error || t("toastCmdErr"));
      lastCodeData = data;
      renderCodeHeader(data);
      $("#codeViewer").textContent = data.source;
    } catch (err) {
      $("#codeViewer").textContent = t("codeLoadError", err.message);
    }
  }

  async function ensureBrain511Loaded() {
    if (brain511) return;
    try {
      const resp = await fetch("/api/brain511", { cache: "no-store" });
      const data = await resp.json();
      if (!data.ok) throw new Error(data.error || t("toastModelMissing"));
      brain511 = data;
      $("#b511Bytes").textContent = `${data.total_bytes} B`;
      $("#protoGrid").innerHTML = LETTERS.split("")
        .map(
          (ch, idx) => `
          <div class="proto-cell" id="pcell_${idx}">
            <canvas id="pcan_${idx}" width="${data.size_n}" height="${data.size_n}"></canvas>
            <span>${ch}</span>
          </div>`
        )
        .join("");
    } catch (err) {
      $("#decodeStatus").textContent = err.message;
    }
  }

  async function runBrain511Decode(animate) {
    await ensureBrain511Loaded();
    if (!brain511) return;
    clearInterval(decodeTimer);

    const n = brain511.size_n;
    const k = brain511.num_classes;
    const d = BigInt(brain511.golomb_d);
    let z = BigInt("0x" + brain511.payload_hex);
    const totalBits = k * n * n;
    const bits = new Uint8Array(totalBits);

    const t0 = performance.now();
    for (let i = 0; i < totalBits; i++) {
      const q = z / d;
      const r = z % d;
      if (r === 0n) {
        bits[i] = 1;
        z = q;
      } else {
        bits[i] = 0;
        z = z - q - 1n;
      }
    }
    brainDecodeMs = (performance.now() - t0).toFixed(1);

    const drawOneClass = (c) => {
      const cv = $(`#pcan_${c}`);
      const cell = $(`#pcell_${c}`);
      if (!cv) return;
      const ctx = cv.getContext("2d");
      const img = ctx.createImageData(n, n);
      const base = c * n * n;
      for (let x = 0; x < n; x++) {
        let acc = 0;
        for (let y = 0; y < n; y++) {
          acc ^= bits[base + y * n + x];
          const off = (y * n + x) * 4;
          if (acc) {
            img.data[off] = 240;
            img.data[off + 1] = 218;
            img.data[off + 2] = 176;
            img.data[off + 3] = 255;
          } else {
            img.data[off] = 15;
            img.data[off + 1] = 21;
            img.data[off + 2] = 32;
            img.data[off + 3] = 255;
          }
        }
      }
      ctx.putImageData(img, 0, 0);
      cell.classList.add("lit");
    };

    if (!animate) {
      for (let c = 0; c < k; c++) drawOneClass(c);
      brainDecodeState = "instant";
      updateDecodeStatusText();
      return;
    }

    for (let c = 0; c < k; c++) {
      $(`#pcell_${c}`)?.classList.remove("lit");
      const cv = $(`#pcan_${c}`);
      if (cv) cv.getContext("2d").clearRect(0, 0, n, n);
    }

    let cur = 0;
    brainDecodeState = "working";
    updateDecodeStatusText();
    decodeTimer = setInterval(() => {
      if (cur >= k) {
        clearInterval(decodeTimer);
        brainDecodeState = "anim";
        updateDecodeStatusText();
        return;
      }
      drawOneClass(cur);
      cur++;
    }, 55);
  }

  /* ── View 4: Verified 3D Benchmarks ──────────────────────────── */
  function barRowHtml(name, valuePct, rightText, fillClass = "", note = "") {
    return `
      <div class="metric-row">
        <div class="metric-head">
          <span class="metric-name">${escapeHtml(name)}</span>
          <span class="metric-val">${escapeHtml(rightText)}</span>
        </div>
        <div class="bar-track"><div class="bar-fill ${fillClass}" style="width:${Math.max(2, Math.min(100, valuePct)).toFixed(1)}%"></div></div>
        ${note ? `<span class="metric-note">${escapeHtml(note)}</span>` : ""}
      </div>`;
  }

  function renderBenchmarks() {
    if (!meta || !meta.benchmarks) return;
    const c = meta.benchmarks.color_3kb || {};
    const g = meta.benchmarks.general_3d || {};
    const b = meta.benchmarks.brain_511 || {};

    const cleanRate = c.clean_rate ?? 0.99;
    const perturbRate = c.perturb_rate ?? 1.0;
    const totalRate = c.overall_rate ?? 0.995;
    const cSlot = c.slot_acc ?? 0.9988;
    const cSlotsP = c.slots_passed ?? 799;
    const cSlotsT = c.slots_total ?? 800;
    const cLb1 = c.cp95_lb_1s ?? 0.9765;
    const cCleanLb = c.clean_lb_1s ?? 0.9534;
    const cPertLb = c.perturb_lb_1s ?? 0.9705;
    const cTotalEp = c.overall_total ?? 200;

    const gTotRate = g.overall_rate ?? 0.77;
    const gTotPassed = g.overall_passed ?? 231;
    const gTotEp = g.overall_total ?? 300;
    const gLb1 = g.cp95_lb_1s ?? 0.7265;
    const gZstdKb = ((g.compressed_bytes ?? 9996) / 1024).toFixed(1);
    const s1Rate = g.s1_rate ?? 0.95;
    const s1Slot = g.s1_slot_acc ?? 0.9875;
    const s1Lb = g.s1_lb_1s ?? 0.8977;
    const s2Rate = g.s2_rate ?? 0.91;
    const s2Slot = g.s2_slot_acc ?? 0.97;
    const s2Lb = g.s2_lb_1s ?? 0.8482;
    const s3Rate = g.s3_rate ?? 0.45;
    const s3Slot = g.s3_slot_acc ?? 0.8115;
    const s3Lb = g.s3_lb_1s ?? 0.3652;

    const mapleRate = b.maple_rate ?? 1.0;
    const pastelRate = b.pastel_rate ?? 0.9712;

    const fmtPair = (rateStr, p, tot) => (lang === "zh" ? `${rateStr}（${p}/${tot}）` : `${rateStr} (${p}/${tot})`);
    const cSub = lang === "zh"
      ? `${cTotalEp} 局盲测 · 零外部参数 · 95% 下界 ${(cLb1 * 100).toFixed(2)}%`
      : `${cTotalEp} blind trials · Zero external weights · 95% LB ${(cLb1 * 100).toFixed(2)}%`;
    const gSub = lang === "zh"
      ? `${gTotEp} 局盲测 · ${gZstdKb} KB zstd-19 · 95% 下界 ${(gLb1 * 100).toFixed(2)}%`
      : `${gTotEp} blind trials · ${gZstdKb} KB zstd-19 · 95% LB ${(gLb1 * 100).toFixed(2)}%`;

    $("#benchContent").innerHTML = `
      <div class="bench-grid">
        <article class="card score-card">
          <div class="score-head">
            <div>
              <h3 class="score-title">${escapeHtml(t("benchSimpleTitle"))}</h3>
              <p class="score-sub">${escapeHtml(cSub)}</p>
            </div>
            <div class="hero-kpi">
              <div class="hero-kpi-val emerald">${pct(totalRate, 1)}</div>
              <div class="hero-kpi-lbl">${escapeHtml(fmtPair(t("benchOverall"), c.overall_passed ?? 199, cTotalEp))}</div>
            </div>
          </div>
          <div class="metric-list">
            ${barRowHtml(t("benchClean"), cleanRate * 100, fmtPair(pct(cleanRate, 1), c.clean_passed ?? 99, c.clean_total ?? 100), "emerald", lang === "zh" ? `95% 下界 ${(cCleanLb * 100).toFixed(2)}%` : `95% LB ${(cCleanLb * 100).toFixed(2)}%`)}
            ${barRowHtml(t("benchPerturb"), perturbRate * 100, fmtPair(pct(perturbRate, 0), c.perturb_passed ?? 100, c.perturb_total ?? 100), "maple", lang === "zh" ? `95% 下界 ${(cPertLb * 100).toFixed(2)}%` : `95% LB ${(cPertLb * 100).toFixed(2)}%`)}
            ${barRowHtml(t("benchSlotFit"), cSlot * 100, fmtPair(pct(cSlot, 2), cSlotsP, cSlotsT), "cyan")}
          </div>
        </article>

        <article class="card score-card">
          <div class="score-head">
            <div>
              <h3 class="score-title">${escapeHtml(t("benchGenTitle"))}</h3>
              <p class="score-sub">${escapeHtml(gSub)}</p>
            </div>
            <div class="hero-kpi">
              <div class="hero-kpi-val cyan">${pct(gTotRate, 1)}</div>
              <div class="hero-kpi-lbl">${escapeHtml(fmtPair(t("benchS1Hero"), gTotPassed, gTotEp))}</div>
            </div>
          </div>
          <div class="metric-list">
            ${barRowHtml(t("benchS1"), s1Rate * 100, fmtPair(pct(s1Rate, 1), g.s1_passed ?? 95, g.s1_total ?? 100), "emerald", t("benchS1Note", pct(s1Slot, 1), `${(s1Lb * 100).toFixed(1)}%`))}
            ${barRowHtml(t("benchS2"), s2Rate * 100, fmtPair(pct(s2Rate, 1), g.s2_passed ?? 91, g.s2_total ?? 100), "cyan", t("benchS2Note", pct(s2Slot, 1), `${(s2Lb * 100).toFixed(1)}%`))}
            ${barRowHtml(t("benchS3"), s3Rate * 100, fmtPair(pct(s3Rate, 1), g.s3_passed ?? 45, g.s3_total ?? 100), "coral", t("benchS3Note", pct(s3Slot, 1), `${(s3Lb * 100).toFixed(1)}%`))}
          </div>
        </article>
      </div>

      <article class="card brain-bench-card">
        <div class="card-head">
          <div>
            <h3 class="score-title">${escapeHtml(t("benchBrainTitle"))}</h3>
            <p class="score-sub">${escapeHtml(t("benchBrainSub"))}</p>
          </div>
          <span class="byte-badge">${b.model_bytes ?? 511} B</span>
        </div>
        <div class="brain-kpi-grid">
          <div class="brain-kpi-tile">
            <div class="brain-kpi-top">
              <span class="brain-kpi-label">${escapeHtml(t("benchMaple"))}</span>
              <span class="brain-kpi-num">${pct(mapleRate, 0)}</span>
            </div>
            <div class="bar-track"><div class="bar-fill emerald" style="width:${(mapleRate * 100).toFixed(1)}%"></div></div>
            <span class="metric-note">${escapeHtml(t("benchMapleNote", b.maple_n ?? 160))}</span>
          </div>
          <div class="brain-kpi-tile">
            <div class="brain-kpi-top">
              <span class="brain-kpi-label">${escapeHtml(t("benchPastel"))}</span>
              <span class="brain-kpi-num" style="color:var(--cyan)">${pct(pastelRate, 1)}</span>
            </div>
            <div class="bar-track"><div class="bar-fill" style="width:${(pastelRate * 100).toFixed(1)}%"></div></div>
            <span class="metric-note">${escapeHtml(t("benchPastelNote", b.pastel_correct ?? 101, b.pastel_total ?? 104))}</span>
          </div>
        </div>
      </article>`;
  }

  /* ── Boot ──────────────────────────────────────────────────── */
  async function init() {
    applyLanguage(lang, false);
    bindTabs();
    bindControls();
    bindOverheadDrag();
    bindShowcaseDrag();
    await refreshMeta();
    await pollState();
    pullShowcaseFrame();
    pullOverheadFrame();
    pullWristFrames();
    startLoops();
  }

  init();
})();
