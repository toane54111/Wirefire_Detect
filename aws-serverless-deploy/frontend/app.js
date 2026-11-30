(() => {
  const cfg = window.WILDFIRE_CONFIG || { API_BASE_URL: "", DEMO_MODE: true, ALERT_THRESHOLD_HA: 10.0 };
  const API_BASE = (cfg.API_BASE_URL || "").replace(/\/+$/, "");
  const IS_DEMO_MODE = cfg.DEMO_MODE || !API_BASE;
  // Cache-buster so browsers never reuse stale demo_cache/*.json or *.png
  const BUILD = String(Date.now());
  const bust = (url) => (url && url.startsWith("./") ? `${url}${url.includes("?") ? "&" : "?"}v=${BUILD}` : url);
  const fetchJson = async (url, opts = {}) => {
    const r = await fetch(bust(url), { cache: "no-store", ...opts });
    const data = await r.json();
    return { ok: r.ok, data };
  };

  const MODEL_META = {
    v3: { label: "Baseline V3", color: "#f59e0b", urlKey: "mask_v3_url" },
    unet: { label: "U-Net", color: "#ef4444", urlKey: "mask_unet_url" },
    upernet: { label: "UPerNet", color: "#22d3ee", urlKey: "mask_upernet_url" },
  };

  const I18N = {
    vi: {
      appTitle: "Sentinel-2 Wildfire Studio",
      navInspector: "Phân tích ảnh", navMap: "Bản đồ Vệ tinh", navOps: "AWS Cloud Ops & Upload", navBench: "Thực nghiệm",
      demoMode: "Local Demo Cache", liveMode: "AWS Cloud Live",
      cfgTitle: "Cấu hình", sourceLabel: "Nguồn ảnh",
      opacityLabel: "Độ đậm lớp phủ", displayLabel: "Kiểu hiển thị (khi chọn 1 model)", dispSide: "Song song", dispSwipe: "Kéo so sánh",
      locatorLabel: "Vị trí cảnh trên bản đồ",
      swipeHint: "Kéo thanh trắng sang trái / phải để so sánh ảnh gốc với vùng cháy",
      chartTitle: "Biểu đồ so sánh diện tích cháy", chartArea: "Diện tích (ha)", chartClusters: "cụm",
      agreeTitle: "Phân tích chồng lớp & độ khớp pixel", agreeA: "Lớp A", agreeB: "Lớp B (so với)",
      agreeBoth: "Trùng khớp", agreeOnlyA: (a) => `Chỉ ${a}`, agreeOnlyB: (b) => `Chỉ ${b}`,
      agreeFP: "Báo dư (FP)", agreeFN: "Bỏ sót (FN)", agreeTP: "Đúng (TP)",
      agreeHint: "Tính trực tiếp trên trình duyệt từ mask PNG của từng mô hình.",
      exportTitle: "Xuất kết quả", exportJson: "Tải report.json", exportCsv: "Tải bảng cụm cháy (.csv)", exportMask: (m) => `Tải mask ${m} (.png)`,
      sourceSample: "Dùng ảnh mẫu (test set)", sourceUpload: "Upload ảnh .tif của bạn",
      modelLabel: "Model", optUnet: "U-Net (best)", optUpernet: "UPerNet", optV3: "Baseline V3 (truyền thống)", optAll: "So sánh cả 3",
      toggleLabels: "Hiện diện tích trên hình",
      toggleLabelsHelp: "Bật để xem nhãn diện tích trên từng cụm. Tắt để xem ảnh sạch (vẫn hover được).",
      device: (live) => live ? "Thiết bị: AWS Lambda Container · ONNX Runtime CPU" : "Thiết bị: Local demo cache · kết quả ONNX Runtime CPU",
      mainTitle: "Phát hiện cháy rừng trên ảnh vệ tinh Sentinel-2",
      mainSubtitle: "Đồ án xử lý ảnh số · So sánh phương pháp truyền thống và deep learning · Triển khai Serverless trên AWS",
      sampleLabel: (n) => `Chọn ảnh (${n} ảnh có sẵn)`,
      uploadReqTitle: "Yêu cầu file upload:",
      uploaderTitle: "Chọn file .tif",
      uploaderHint: "Kéo thả hoặc bấm để chọn · Upload thẳng lên Amazon S3 (Presigned URL)",
      btnUpload: "Upload lên S3 & Phân tích",
      result: "Kết quả", pixelSize: "Kích thước pixel", image: "Ảnh",
      original: "Ảnh gốc", dim: "Kích thước", bands: "Số band", pxSize: "Pixel size",
      totalArea: "Tổng diện tích cháy", clusters: "Số cụm cháy", totalPx: "Tổng pixel cháy",
      detail: (n, m) => `Chi tiết ${n} cụm cháy · ${m}`,
      noClusters: "Không có cụm cháy nào ≥ 1 ha.",
      thArea: "Diện tích", thPx: "Pixel", thPos: "Vị trí (x, y)", thSize: "Kích thước",
      gtExpander: "Xem Ground Truth để so sánh", gt: "Ground Truth",
      gtErrTitle: "Sai số diện tích so với Ground Truth",
      thModel: "Mô hình", thPred: "Dự đoán", thErr: "Sai số",
      running: "Đang chạy...", loading: "Đang tải kết quả...",
      missingModel: (m) => `Kết quả hiện tại không có ${m}. Hãy tải lại trang (Ctrl + Shift + R) hoặc chạy lại job.`,
      alertHigh: (ha, thr) => `Cảnh báo cháy rừng: ${ha.toFixed(2)} ha ≥ ${thr} ha — đã kích hoạt Amazon SNS`,
      alertSafe: (ha, thr) => `Dưới ngưỡng cảnh báo: ${ha.toFixed(2)} ha < ${thr} ha — không gửi SNS`,
      uploadDemo: "Chế độ Local Demo Cache chưa kết nối API Gateway. Sau khi deploy lên AWS, điền API_BASE_URL trong frontend/config.js để upload thật.",
      uploadOk: (n, mb) => `Đã chọn file: ${n} (${mb} MB)`,
      demoErrorMsg: "File 3-band bị từ chối ở lớp kiểm tra (ValidationError: Sentinel-2 L2A requires 12 bands). Trên AWS Live, SQS sẽ chuyển message vào Dead-Letter Queue và kích hoạt CloudWatch Alarm.",
      inspect: "Xem kết quả",
      mapOverlay: "Cảnh cháy rừng Sentinel-2",
      pipeline: "Trạng thái Pipeline AWS Serverless",
      uploadCard: "Upload GeoTIFF 12-band qua S3 Presigned URL", opsModel: "Chế độ suy luận khi chạy",
      dropzone: "Chọn file GeoTIFF 12 band (.tif / .tiff)",
      dropzoneHint: "Đẩy thẳng lên S3 bỏ qua giới hạn 10 MB của API Gateway (tối đa 2000×2000 px)",
      validation: "Kiểm tra 3 lớp: .tif/.tiff · đủ 12 band S2L2A · reflectance [0, 2]",
      dlqCard: "Kiểm thử Chịu lỗi (SQS DLQ & CloudWatch Alarm)",
      dlqDesc: "Gửi file giả lập RGB 3-band (invalid_3band_corrupted.tif) để kiểm chứng Worker từ chối đúng chuẩn, ghi lỗi DynamoDB và đẩy message sang Dead-Letter Queue sau 2 lần retry.",
      btnDlq: "Chạy kiểm thử file lỗi 3-band",
      jobsTable: "Bảng lịch sử xử lý (Amazon DynamoDB: WildfireJobs)",
      uploadReq: [
        "Đuôi <code>.tif</code> hoặc <code>.tiff</code>",
        "12 band (Sentinel-2 L2A)",
        "Giá trị reflectance [0, 2]",
        "Kích thước tối đa: 2000×2000 pixel",
        "Khuyến nghị: file <code>S2L2A.tif</code> từ dataset Wildfires-CEMS",
      ],
    },
    en: {
      appTitle: "Sentinel-2 Wildfire Studio",
      navInspector: "Analysis", navMap: "Satellite Map", navOps: "AWS Cloud Ops & Upload", navBench: "Benchmarks",
      demoMode: "Local Demo Cache", liveMode: "AWS Cloud Live",
      cfgTitle: "Settings", sourceLabel: "Image source",
      opacityLabel: "Mask opacity", displayLabel: "Display mode (single model)", dispSide: "Side by side", dispSwipe: "Swipe",
      locatorLabel: "Scene location",
      swipeHint: "Drag the white handle left / right to compare the raw image with the burn mask",
      chartTitle: "Burned area comparison chart", chartArea: "Area (ha)", chartClusters: "clusters",
      agreeTitle: "Overlay & pixel agreement analysis", agreeA: "Layer A", agreeB: "Layer B (reference)",
      agreeBoth: "Overlap", agreeOnlyA: (a) => `Only ${a}`, agreeOnlyB: (b) => `Only ${b}`,
      agreeFP: "Over-predicted (FP)", agreeFN: "Missed (FN)", agreeTP: "Correct (TP)",
      agreeHint: "Computed in the browser directly from each model's mask PNG.",
      exportTitle: "Export results", exportJson: "Download report.json", exportCsv: "Download cluster table (.csv)", exportMask: (m) => `Download ${m} mask (.png)`,
      sourceSample: "Use sample image (test set)", sourceUpload: "Upload your own .tif",
      modelLabel: "Model", optUnet: "U-Net (best)", optUpernet: "UPerNet", optV3: "Baseline V3 (traditional)", optAll: "Compare all 3",
      toggleLabels: "Show area labels on image",
      toggleLabelsHelp: "Turn on to label every cluster with its area. Off keeps the image clean (hover still works).",
      device: (live) => live ? "Device: AWS Lambda Container · ONNX Runtime CPU" : "Device: Local demo cache · ONNX Runtime CPU results",
      mainTitle: "Wildfire detection on Sentinel-2 satellite imagery",
      mainSubtitle: "Digital image processing project · Traditional vs deep learning · Serverless deployment on AWS",
      sampleLabel: (n) => `Choose image (${n} available)`,
      uploadReqTitle: "Upload requirements:",
      uploaderTitle: "Choose a .tif file",
      uploaderHint: "Drag & drop or click · Uploaded directly to Amazon S3 (Presigned URL)",
      btnUpload: "Upload to S3 & Analyze",
      result: "Result", pixelSize: "Pixel size", image: "Image",
      original: "Original image", dim: "Size", bands: "Bands", pxSize: "Pixel size",
      totalArea: "Total burned area", clusters: "Burn clusters", totalPx: "Burned pixels",
      detail: (n, m) => `Details of ${n} burn clusters · ${m}`,
      noClusters: "No burn clusters ≥ 1 ha.",
      thArea: "Area", thPx: "Pixels", thPos: "Position (x, y)", thSize: "Size",
      gtExpander: "Show Ground Truth for comparison", gt: "Ground Truth",
      gtErrTitle: "Area error versus Ground Truth",
      thModel: "Model", thPred: "Predicted", thErr: "Error",
      running: "Running...", loading: "Loading results...",
      missingModel: (m) => `The current result has no ${m}. Hard-reload (Ctrl + Shift + R) or re-run the job.`,
      alertHigh: (ha, thr) => `Wildfire alert: ${ha.toFixed(2)} ha ≥ ${thr} ha — Amazon SNS triggered`,
      alertSafe: (ha, thr) => `Below alert threshold: ${ha.toFixed(2)} ha < ${thr} ha — SNS suppressed`,
      uploadDemo: "Local Demo Cache has no API Gateway. After deploying to AWS, set API_BASE_URL in frontend/config.js to upload for real.",
      uploadOk: (n, mb) => `Selected file: ${n} (${mb} MB)`,
      demoErrorMsg: "3-band file rejected by the validation layer (ValidationError: Sentinel-2 L2A requires 12 bands). On AWS Live, SQS routes this message to the Dead-Letter Queue and triggers a CloudWatch Alarm.",
      inspect: "View result",
      mapOverlay: "Sentinel-2 wildfire scenes",
      pipeline: "AWS Serverless Pipeline Status",
      uploadCard: "Upload 12-band GeoTIFF via S3 Presigned URL", opsModel: "Inference mode",
      dropzone: "Select a 12-band GeoTIFF (.tif / .tiff)",
      dropzoneHint: "Direct S3 PUT bypassing the 10 MB API Gateway limit (max 2000×2000 px)",
      validation: "3-layer check: .tif/.tiff · 12 S2L2A bands · reflectance [0, 2]",
      dlqCard: "Fault-Tolerance Test (SQS DLQ & CloudWatch Alarm)",
      dlqDesc: "Submit a deliberate 3-band RGB file (invalid_3band_corrupted.tif) to verify strict validation, DynamoDB FAILED logging, and SQS Dead-Letter Queue routing.",
      btnDlq: "Run 3-band error test",
      jobsTable: "Job History (Amazon DynamoDB: WildfireJobs)",
      uploadReq: [
        "Extension <code>.tif</code> or <code>.tiff</code>",
        "12 bands (Sentinel-2 L2A)",
        "Reflectance values in [0, 2]",
        "Maximum size: 2000×2000 pixels",
        "Recommended: <code>S2L2A.tif</code> from the Wildfires-CEMS dataset",
      ],
    },
  };

  const state = {
    lang: "vi",
    theme: "light",
    activeView: "inspector",
    source: "sample",
    model: "unet",
    showLabels: false,
    opacity: 1,
    display: "side",
    agreeA: "unet",
    agreeB: "gt",
    maskCache: {},
    miniMap: null,
    miniLayer: null,
    samples: [],
    sampleReports: {},
    currentJob: null,
    currentSampleId: null,
    history: [],
    stFile: null,
    opsFile: null,
    pollTimer: null,
    fullMap: null,
    mapLayersById: {},
    mapAllBounds: [],
  };

  const $ = (id) => document.getElementById(id);
  const t = () => I18N[state.lang];
  const esc = (v) => String(v ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  function formatArea(m2) {
    if (m2 >= 1_000_000) return `${(m2 / 1_000_000).toFixed(2)} km²`;
    if (m2 >= 10_000) return `${(m2 / 10_000).toFixed(2)} ha`;
    return `${Math.round(m2)} m²`;
  }

  // ------------------------------------------------------------------
  // View switching, theme, language
  // ------------------------------------------------------------------
  function switchView(viewName) {
    state.activeView = viewName;
    document.querySelectorAll(".wf-nav-tab").forEach((b) => b.classList.toggle("active", b.dataset.view === viewName));
    document.querySelectorAll(".wf-view").forEach((sec) => sec.classList.toggle("active", sec.id === `view-${viewName}`));
    if (viewName === "map") {
      initFullMap();
      setTimeout(() => state.fullMap && state.fullMap.invalidateSize(), 60);
    } else if (viewName === "inspector") {
      setTimeout(resizePlots, 60);
    }
  }

  function resizePlots() {
    document.querySelectorAll(".st-plot").forEach((el) => {
      if (el.data) { try { Plotly.Plots.resize(el); } catch {} }
    });
  }

  function applyTheme(theme) {
    state.theme = theme;
    document.documentElement.setAttribute("data-bs-theme", theme);
    $("icon-theme").className = theme === "dark" ? "ti ti-sun" : "ti ti-moon";
    if (state.currentJob) renderResults();
  }

  const setText = (id, text) => { const el = $(id); if (el) el.textContent = text; };

  function applyLanguage() {
    const tr = t();
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const v = tr[el.dataset.i18n];
      if (typeof v === "string") el.textContent = v;
    });
    setText("app-title", tr.appTitle);
    setText("nav-lbl-inspector", tr.navInspector);
    setText("nav-lbl-map", tr.navMap);
    setText("nav-lbl-ops", tr.navOps);
    setText("nav-lbl-bench", tr.navBench);
    setText("mode-badge-text", IS_DEMO_MODE ? tr.demoMode : tr.liveMode);
    $("mode-badge").className = IS_DEMO_MODE
      ? "badge bg-amber-lt d-none d-md-inline-flex align-items-center gap-1 py-1 px-2"
      : "badge bg-green-lt d-none d-md-inline-flex align-items-center gap-1 py-1 px-2";
    setText("st-device-caption", tr.device(!IS_DEMO_MODE));
    $("st-upload-req").innerHTML = tr.uploadReq.map((li) => `<li>${li}</li>`).join("");
    setText("st-sample-label", tr.sampleLabel(state.samples.filter((s) => !s.is_error_test).length));
    if (state.stFile) setText("st-file-name", tr.uploadOk(state.stFile.name, (state.stFile.size / 1048576).toFixed(2)));

    // Other views
    const mapTitle = $("lbl-map-overlay-title");
    if (mapTitle) mapTitle.innerHTML = `<i class="ti ti-world me-1"></i>${tr.mapOverlay}`;
    setText("lbl-pipeline-status", tr.pipeline);
    setText("lbl-upload-card", tr.uploadCard);
    setText("lbl-ops-model", tr.opsModel);
    setText("lbl-dropzone", tr.dropzone);
    setText("lbl-dropzone-hint", tr.dropzoneHint);
    setText("lbl-validation-rules", tr.validation);
    setText("lbl-btn-upload", tr.btnUpload);
    setText("lbl-dlq-card", tr.dlqCard);
    setText("lbl-dlq-desc", tr.dlqDesc);
    setText("lbl-btn-dlq", tr.btnDlq);
    setText("lbl-jobs-table", tr.jobsTable);

    $("btn-lang-vi").className = state.lang === "vi" ? "btn btn-primary" : "btn btn-outline-light";
    $("btn-lang-en").className = state.lang === "en" ? "btn btn-primary" : "btn btn-outline-light";

    renderSampleSelect();
    renderMapSceneList();
    renderJobsTable();
    if (state.currentJob) renderResults();
  }

  // ------------------------------------------------------------------
  // Plot (same visual grammar as ve_plotly_interactive in 17_web_app.py)
  // ------------------------------------------------------------------
  function renderPlot(div, rgbUrl, maskUrl, clusters, width, height, showLabels, plotHeight) {
    const images = [{ source: rgbUrl, xref: "x", yref: "y", x: 0, y: 0, sizex: width, sizey: height, sizing: "stretch", layer: "below" }];
    if (maskUrl) images.push({ source: maskUrl, xref: "x", yref: "y", x: 0, y: 0, sizex: width, sizey: height, sizing: "stretch", layer: "above", opacity: state.opacity });

    const shapes = [];
    const traces = [];
    if (clusters && clusters.length) {
      clusters.forEach((c) => {
        const [x, y, w, h] = c.bbox;
        shapes.push({ type: "rect", x0: x, y0: y, x1: x + w, y1: y + h, line: { color: "yellow", width: 1.5, dash: "dot" }, fillcolor: "rgba(0,0,0,0)" });
      });
      traces.push({
        x: clusters.map((c) => c.centroid[0]),
        y: clusters.map((c) => c.centroid[1]),
        mode: showLabels ? "markers+text" : "markers",
        marker: { size: 20, color: "rgba(255,255,0,0)", line: { color: "yellow", width: 2 } },
        text: showLabels ? clusters.map((c, i) => `#${i + 1}<br>${formatArea(c.area_m2)}`) : undefined,
        textposition: "middle center",
        textfont: { color: "white", size: 11 },
        hovertext: clusters.map((c, i) => `<b>${state.lang === "vi" ? "Cụm" : "Cluster"} #${i + 1}</b><br>${t().thArea}: ${formatArea(c.area_m2)}<br>${t().thPx}: ${c.n_pixels.toLocaleString()}<br>Bounding box: ${c.bbox[2]}×${c.bbox[3]} pixel`),
        hoverinfo: "text",
        showlegend: false,
      });
    }

    const bg = state.theme === "dark" ? "#182433" : "white";
    Plotly.react(div, traces, {
      margin: { l: 0, r: 0, t: 0, b: 0 },
      height: plotHeight,
      paper_bgcolor: bg,
      plot_bgcolor: bg,
      hovermode: "closest",
      images,
      shapes,
      xaxis: { visible: false, range: [0, width], constrain: "domain" },
      yaxis: { visible: false, range: [height, 0], scaleanchor: "x", scaleratio: 1 },
    }, { responsive: true, displaylogo: false });
  }

  // ------------------------------------------------------------------
  // Results rendering (layout mirrors 17_web_app.py main())
  // ------------------------------------------------------------------
  function metricsHtml(items) {
    return `<div class="st-metrics">${items.map(([l, v]) => `
      <div><div class="st-metric-label">${esc(l)}</div><div class="st-metric-value" title="${esc(v)}">${esc(v)}</div></div>`).join("")}</div>`;
  }

  function originalColHtml(meta, plotId) {
    const tr = t();
    return `
      <div>
        <h3 class="st-col-title"><i class="ti ti-photo"></i>${tr.original}</h3>
        ${metricsHtml([[tr.dim, `${meta.width}×${meta.height}`], [tr.bands, String(meta.bands || 12)], [tr.pxSize, `${Number(meta.pixel_area_m2).toFixed(1)} m²`]])}
        <div id="${plotId}" class="st-plot"></div>
      </div>`;
  }

  function modelColHtml(key, data, plotId) {
    const tr = t();
    const meta = MODEL_META[key];
    if (!data) {
      return `
        <div>
          <h3 class="st-col-title"><i class="wf-dot" style="background:${meta.color}"></i>${meta.label}</h3>
          <div class="st-msg st-msg-warn"><i class="ti ti-alert-triangle"></i><div>${tr.missingModel(meta.label)}</div></div>
        </div>`;
    }
    return `
      <div>
        <h3 class="st-col-title"><i class="wf-dot" style="background:${meta.color}"></i>${meta.label}</h3>
        ${metricsHtml([[tr.totalArea, formatArea(data.area_m2)], [tr.clusters, String(data.cluster_count)], [tr.totalPx, data.n_pixels.toLocaleString()]])}
        <div id="${plotId}" class="st-plot"></div>
      </div>`;
  }

  function clusterExpanderHtml(key, data) {
    const tr = t();
    if (!data || !data.clusters || !data.clusters.length) return "";
    const rows = data.clusters.map((c, i) => `
      <tr><td>${i + 1}</td><td>${formatArea(c.area_m2)}</td><td>${c.n_pixels.toLocaleString()}</td>
      <td>(${Math.round(c.centroid[0])}, ${Math.round(c.centroid[1])})</td><td>${c.bbox[2]}×${c.bbox[3]}</td></tr>`).join("");
    return `
      <details class="st-expander">
        <summary><i class="ti ti-list-details"></i>${tr.detail(data.clusters.length, MODEL_META[key].label)}</summary>
        <div class="st-expander-body table-responsive">
          <table class="table table-sm table-vcenter st-table mb-0">
            <thead><tr><th>#</th><th>${tr.thArea}</th><th>${tr.thPx}</th><th>${tr.thPos}</th><th>${tr.thSize}</th></tr></thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
      </details>`;
  }

  function gtClusterExpanderHtml(sample) {
    const tr = t();
    const list = sample.gt_clusters || [];
    if (!list.length) return "";
    const rows = list.map((c, i) => `
      <tr><td>${i + 1}</td><td>${formatArea(c.area_m2)}</td><td>${c.n_pixels.toLocaleString()}</td>
      <td>(${Math.round(c.centroid[0])}, ${Math.round(c.centroid[1])})</td><td>${c.bbox[2]}×${c.bbox[3]}</td></tr>`).join("");
    return `
      <details class="st-expander">
        <summary><i class="ti ti-list-details"></i>${tr.detail(sample.gt_cluster_count ?? list.length, tr.gt)}</summary>
        <div class="st-expander-body table-responsive">
          <table class="table table-sm table-vcenter st-table mb-0">
            <thead><tr><th>#</th><th>${tr.thArea}</th><th>${tr.thPx}</th><th>${tr.thPos}</th><th>${tr.thSize}</th></tr></thead>
            <tbody>${rows}</tbody>
          </table>
        </div>
      </details>`;
  }

  function renderResults() {
    const area = $("st-result-area");
    const job = state.currentJob;
    if (!job || !job.report) return;
    const tr = t();
    const report = job.report;
    const meta = report.metadata;
    const models = report.models || {};
    const sample = state.samples.find((s) => s.id === job.sample_id);
    const isAll = state.model === "all";
    const plotH = isAll ? 380 : 550;
    const thr = report.alert_threshold_ha || cfg.ALERT_THRESHOLD_HA || 10;

    // Alert line (AWS SNS addition)
    const alertKey = isAll ? (models.unet ? "unet" : report.primary_model) : state.model;
    const alertData = models[alertKey];
    let alertHtml = "";
    if (alertData) {
      const high = alertData.area_ha >= thr;
      alertHtml = `<div class="st-msg ${high ? "st-msg-error" : "st-msg-success"}">
        <i class="ti ${high ? "ti-bell-ringing" : "ti-shield-check"}"></i>
        <div>${high ? tr.alertHigh(alertData.area_ha, thr) : tr.alertSafe(alertData.area_ha, thr)} <span class="opacity-75">(${MODEL_META[alertKey].label})</span></div>
      </div>`;
    }

    const rerunBtn = (!IS_DEMO_MODE && sample && !sample.is_error_test)
      ? `<button type="button" id="st-btn-rerun-aws" class="btn btn-sm btn-outline-primary"><i class="ti ti-refresh me-1"></i>${state.lang === "vi" ? "Chạy lại trên AWS" : "Re-run on AWS"}</button>`
      : "";
    const header = `
      <div class="d-flex flex-wrap align-items-center justify-content-between gap-2">
        <h2 class="st-result-title mb-0">${tr.result} · ${esc(sample ? sample.id : report.filename)}</h2>
        ${rerunBtn}
      </div>
      <div class="st-caption">${tr.pixelSize}: ~${Number(meta.pixel_area_m2).toFixed(1)} m² · ${tr.image}: ${meta.width}×${meta.height} pixel · ${report.total_processing_ms} ms</div>
      ${alertHtml}`;

    let body = "";
    const plots = [];
    if (isAll) {
      body = `<div class="st-cols st-cols-4 st-compact">
        ${originalColHtml(meta, "st-plot-orig")}
        ${modelColHtml("v3", models.v3, "st-plot-v3")}
        ${modelColHtml("unet", models.unet, "st-plot-unet")}
        ${modelColHtml("upernet", models.upernet, "st-plot-upernet")}
      </div>
      <hr class="st-hr" />
      <div class="st-cols st-cols-3">
        <div>${clusterExpanderHtml("v3", models.v3)}</div>
        <div>${clusterExpanderHtml("unet", models.unet)}</div>
        <div>${clusterExpanderHtml("upernet", models.upernet)}</div>
      </div>`;
      plots.push(["st-plot-orig", null, []]);
      ["v3", "unet", "upernet"].forEach((k) => { if (models[k]) plots.push([`st-plot-${k}`, k, models[k].clusters]); });
    } else {
      const k = state.model;
      if (state.display === "swipe" && models[k]) {
        body = `
          <h3 class="st-col-title"><i class="wf-dot" style="background:${MODEL_META[k].color}"></i>${MODEL_META[k].label}</h3>
          ${metricsHtml([[tr.totalArea, formatArea(models[k].area_m2)], [tr.clusters, String(models[k].cluster_count)], [tr.totalPx, models[k].n_pixels.toLocaleString()]])}
          ${swipeHtml(job, k, meta)}
          <hr class="st-hr" />
          ${clusterExpanderHtml(k, models[k])}`;
      } else {
        body = `<div class="st-cols st-cols-2">
          ${originalColHtml(meta, "st-plot-orig")}
          ${modelColHtml(k, models[k], `st-plot-${k}`)}
        </div>
        <hr class="st-hr" />
        ${clusterExpanderHtml(k, models[k])}`;
        plots.push(["st-plot-orig", null, []]);
        if (models[k]) plots.push([`st-plot-${k}`, k, models[k].clusters]);
      }
    }

    // Ground Truth expander (available for benchmark sample scenes in both Demo and AWS Live)
    let gtHtml = "";
    const gtUrl = sample && sample.gt_preview_file ? `./demo_cache/${sample.gt_preview_file}` : null;
    if (gtUrl) {
      const errRows = ["v3", "unet", "upernet"].filter((k) => models[k]).map((k) => {
        const d = models[k];
        const diff = d.area_ha - sample.gt_ha;
        const pct = sample.gt_ha > 0 ? `${((Math.abs(diff) / sample.gt_ha) * 100).toFixed(1)}%` : "—";
        return `<tr><td><i class="wf-dot me-2" style="background:${MODEL_META[k].color}"></i>${MODEL_META[k].label}</td><td>${d.area_ha.toFixed(2)} ha</td><td>${sample.gt_ha.toFixed(2)} ha</td><td>${diff >= 0 ? "+" : ""}${diff.toFixed(2)} ha (${pct})</td></tr>`;
      }).join("");
      gtHtml = `
        <hr class="st-hr" />
        <details class="st-expander" id="st-gt-expander">
          <summary><i class="ti ti-chart-dots"></i>${tr.gtExpander}</summary>
          <div class="st-expander-body">
            <div class="st-cols st-cols-2">
              ${originalColHtml(meta, "st-plot-gt-orig")}
              <div>
                <h3 class="st-col-title"><i class="wf-dot" style="background:#10b981"></i>${tr.gt}</h3>
                ${metricsHtml([[tr.totalArea, `${sample.gt_ha} ha`], [tr.clusters, sample.gt_cluster_count != null ? String(sample.gt_cluster_count) : "—"], [tr.totalPx, sample.gt_pixels.toLocaleString()]])}
                <div id="st-plot-gt" class="st-plot"></div>
              </div>
            </div>
            ${gtClusterExpanderHtml(sample)}
            <div class="st-label mt-3">${tr.gtErrTitle}</div>
            <div class="table-responsive border rounded">
              <table class="table table-sm table-vcenter st-table mb-0">
                <thead><tr><th>${tr.thModel}</th><th>${tr.thPred}</th><th>${tr.gt}</th><th>${tr.thErr}</th></tr></thead>
                <tbody>${errRows}</tbody>
              </table>
            </div>
          </div>
        </details>`;
    }

    const wasGtOpen = $("st-gt-expander") ? $("st-gt-expander").open : false;
    const wasAgreeOpen = $("st-agree-expander") ? $("st-agree-expander").open : false;
    area.innerHTML = header + body + extrasHtml(job, models, sample, gtUrl) + gtHtml;

    const rgbUrl = bust(job.rgb_url);
    const fitHeight = (el, maxH) => {
      const w = el.clientWidth || 500;
      return Math.max(220, Math.round(Math.min(maxH, (w * meta.height) / meta.width)));
    };
    plots.forEach(([id, key, clusters]) => {
      const maskUrl = key ? bust(job[MODEL_META[key].urlKey]) : null;
      const el = $(id);
      renderPlot(el, rgbUrl, maskUrl, clusters, meta.width, meta.height, state.showLabels, fitHeight(el, plotH));
    });

    if (gtUrl) {
      const exp = $("st-gt-expander");
      const drawGt = () => {
        const a = $("st-plot-gt-orig");
        const b = $("st-plot-gt");
        renderPlot(a, rgbUrl, null, [], meta.width, meta.height, false, fitHeight(a, 550));
        renderPlot(b, rgbUrl, bust(gtUrl), sample.gt_clusters || [], meta.width, meta.height, state.showLabels, fitHeight(b, 550));
      };
      if (wasGtOpen) { exp.open = true; drawGt(); }
      exp.addEventListener("toggle", () => { if (exp.open) drawGt(); });
    }

    const btnRerun = $("st-btn-rerun-aws");
    if (btnRerun && sample) btnRerun.addEventListener("click", () => runSample(sample.id, "all", true));
    wireSwipe();
    renderAreaChart(models, sample);
    wireAgreement(job, models, sample, gtUrl, meta, wasAgreeOpen);
    wireExports(job, models, sample);
    updateMiniMap(meta);
  }

  // ------------------------------------------------------------------
  // Extra UI features: swipe, chart, agreement, export, mini map, gallery
  // ------------------------------------------------------------------
  function swipeHtml(job, key, meta) {
    const ratio = meta.width / meta.height;
    return `
      <div id="st-swipe" class="st-swipe-box" tabindex="0" style="aspect-ratio:${meta.width}/${meta.height}; width:min(100%, calc(72vh * ${ratio.toFixed(4)}));">
        <img src="${bust(job.rgb_url)}" alt="RGB" />
        <div id="st-swipe-mask" class="st-swipe-mask" style="clip-path: inset(0 0 0 50%);">
          <img src="${bust(job.rgb_url)}" alt="" />
          <img src="${bust(job[MODEL_META[key].urlKey])}" alt="mask" style="opacity:${state.opacity}" />
        </div>
        <div id="st-swipe-divider" class="wf-swipe-divider" style="left:50%;"><div class="wf-swipe-handle"><i class="ti ti-arrows-horizontal"></i></div></div>
        <div class="wf-swipe-label wf-swipe-label-left">${t().original}</div>
        <div class="wf-swipe-label wf-swipe-label-right">${MODEL_META[key].label}</div>
      </div>
      <div class="st-caption text-center mt-2">${t().swipeHint}</div>`;
  }

  function wireSwipe() {
    const box = $("st-swipe");
    if (!box) return;
    let dragging = false;
    const set = (pct) => {
      pct = Math.max(0, Math.min(100, pct));
      $("st-swipe-mask").style.clipPath = `inset(0 0 0 ${pct}%)`;
      $("st-swipe-divider").style.left = `${pct}%`;
      box.dataset.pct = pct;
    };
    const fromX = (x) => { const r = box.getBoundingClientRect(); if (r.width) set(((x - r.left) / r.width) * 100); };
    box.addEventListener("pointerdown", (e) => { dragging = true; box.setPointerCapture(e.pointerId); fromX(e.clientX); });
    box.addEventListener("pointermove", (e) => { if (dragging) fromX(e.clientX); });
    box.addEventListener("pointerup", () => { dragging = false; });
    box.addEventListener("pointercancel", () => { dragging = false; });
    box.addEventListener("keydown", (e) => {
      const cur = Number(box.dataset.pct || 50);
      if (e.key === "ArrowLeft") set(cur - 5);
      if (e.key === "ArrowRight") set(cur + 5);
    });
  }

  function extrasHtml(job, models, sample, gtUrl) {
    const tr = t();
    const layerOpts = ["unet", "upernet", "v3"].filter((k) => models[k]).map((k) => [k, MODEL_META[k].label]);
    if (gtUrl) layerOpts.push(["gt", tr.gt]);
    if (!layerOpts.some(([k]) => k === state.agreeA)) state.agreeA = layerOpts[0] ? layerOpts[0][0] : "unet";
    if (!layerOpts.some(([k]) => k === state.agreeB) || state.agreeB === state.agreeA) {
      const alt = layerOpts.find(([k]) => k !== state.agreeA);
      state.agreeB = alt ? alt[0] : state.agreeA;
    }
    const opt = (sel) => layerOpts.map(([k, l]) => `<option value="${k}" ${k === sel ? "selected" : ""}>${esc(l)}</option>`).join("");
    const maskBtns = ["unet", "upernet", "v3"].filter((k) => models[k] && job[MODEL_META[k].urlKey])
      .map((k) => `<a class="btn btn-outline-secondary btn-sm" download="${esc((sample ? sample.id : "scene") + "_mask_" + k + ".png")}" href="${esc(job[MODEL_META[k].urlKey])}"><i class="ti ti-photo-down me-1"></i>${tr.exportMask(MODEL_META[k].label)}</a>`).join("");

    return `
      <div class="st-card">
        <div class="st-card-title"><i class="ti ti-chart-bar"></i>${tr.chartTitle}</div>
        <div id="st-area-chart" style="width:100%;height:260px;"></div>
      </div>

      <details class="st-expander" id="st-agree-expander">
        <summary><i class="ti ti-stack-2"></i>${tr.agreeTitle}</summary>
        <div class="st-expander-body">
          <div class="d-flex flex-wrap gap-3 mb-3">
            <div style="min-width:200px;"><label class="st-label" for="st-agree-a">${tr.agreeA}</label><select id="st-agree-a" class="form-select">${opt(state.agreeA)}</select></div>
            <div style="min-width:200px;"><label class="st-label" for="st-agree-b">${tr.agreeB}</label><select id="st-agree-b" class="form-select">${opt(state.agreeB)}</select></div>
          </div>
          <div class="st-agree-grid">
            <div>
              <img id="st-agree-img" class="st-agree-img" alt="agreement map" />
              <div id="st-agree-legend" class="st-legend"></div>
            </div>
            <div>
              <div id="st-agree-metrics"></div>
              <div class="st-caption mt-2">${tr.agreeHint}</div>
            </div>
          </div>
        </div>
      </details>

      <div class="st-card">
        <div class="st-card-title"><i class="ti ti-download"></i>${tr.exportTitle}</div>
        <div class="st-export-row">
          <button type="button" id="st-export-json" class="btn btn-outline-primary btn-sm"><i class="ti ti-file-code me-1"></i>${tr.exportJson}</button>
          <button type="button" id="st-export-csv" class="btn btn-outline-primary btn-sm"><i class="ti ti-file-spreadsheet me-1"></i>${tr.exportCsv}</button>
          ${maskBtns}
        </div>
      </div>`;
  }

  function renderAreaChart(models, sample) {
    const el = $("st-area-chart");
    if (!el) return;
    const tr = t();
    const keys = ["v3", "unet", "upernet"].filter((k) => models[k]);
    const labels = keys.map((k) => MODEL_META[k].label);
    const values = keys.map((k) => models[k].area_ha);
    const colors = keys.map((k) => MODEL_META[k].color);
    const clusters = keys.map((k) => models[k].cluster_count);
    if (sample && sample.gt_ha != null) {
      labels.push(tr.gt);
      values.push(sample.gt_ha);
      colors.push("#10b981");
      clusters.push(sample.gt_cluster_count ?? "—");
    }
    const dark = state.theme === "dark";
    const fg = dark ? "#e2e8f0" : "#1e293b";
    Plotly.react(el, [{
      type: "bar",
      orientation: "h",
      y: labels,
      x: values,
      marker: { color: colors },
      text: values.map((v, i) => `${v.toFixed(2)} ha · ${clusters[i]} ${tr.chartClusters}`),
      textposition: "outside",
      cliponaxis: false,
      hovertemplate: "%{y}: %{x:.2f} ha<extra></extra>",
    }], {
      margin: { l: 100, r: 20, t: 10, b: 40 },
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      font: { color: fg, size: 12 },
      xaxis: { title: tr.chartArea, gridcolor: dark ? "#334155" : "#e2e8f0", zeroline: false, range: [0, Math.max(...values, 1) * 1.35] },
      yaxis: { autorange: "reversed" },
      shapes: sample && sample.gt_ha != null ? [{ type: "line", layer: "below", x0: sample.gt_ha, x1: sample.gt_ha, yref: "paper", y0: 0, y1: 1, line: { color: "#10b981", dash: "dot", width: 1 } }] : [],
    }, { responsive: true, displaylogo: false, displayModeBar: false });
  }

  function loadImage(url) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      if (/^https?:\/\//i.test(url)) img.crossOrigin = "anonymous";
      img.onload = () => resolve(img);
      img.onerror = reject;
      img.src = url;
    });
  }

  async function loadMaskBits(url, w, h) {
    if (state.maskCache[url]) return state.maskCache[url];
    const img = await loadImage(url);
    const c = document.createElement("canvas");
    c.width = w; c.height = h;
    const ctx = c.getContext("2d");
    ctx.drawImage(img, 0, 0, w, h);
    const d = ctx.getImageData(0, 0, w, h).data;
    const bits = new Uint8Array(w * h);
    for (let i = 0; i < bits.length; i++) bits[i] = d[i * 4 + 3] > 0 ? 1 : 0;
    state.maskCache[url] = bits;
    return bits;
  }

  function hexToRgb(hex) {
    const n = parseInt(hex.slice(1), 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }

  function wireAgreement(job, models, sample, gtUrl, meta, wasOpen) {
    const exp = $("st-agree-expander");
    if (!exp) return;
    const tr = t();
    const layerUrl = (k) => (k === "gt" ? gtUrl : job[MODEL_META[k]?.urlKey]);
    const layerLabel = (k) => (k === "gt" ? tr.gt : MODEL_META[k].label);
    const layerColor = (k) => (k === "gt" ? "#10b981" : MODEL_META[k].color);

    const compute = async () => {
      const a = state.agreeA;
      const b = state.agreeB;
      const urlA = layerUrl(a);
      const urlB = layerUrl(b);
      if (!urlA || !urlB) return;
      const w = meta.width;
      const h = meta.height;
      const [bitsA, bitsB, rgbImg] = await Promise.all([
        loadMaskBits(bust(urlA), w, h),
        loadMaskBits(bust(urlB), w, h),
        loadImage(bust(job.rgb_url)),
      ]);
      const c = document.createElement("canvas");
      c.width = w; c.height = h;
      const ctx = c.getContext("2d");
      ctx.drawImage(rgbImg, 0, 0, w, h);
      const img = ctx.getImageData(0, 0, w, h);
      const px = img.data;
      const isGtRef = b === "gt";
      const colA = isGtRef ? [239, 68, 68] : hexToRgb(layerColor(a));
      const colB = isGtRef ? [59, 130, 246] : hexToRgb(layerColor(b));
      let both = 0, onlyA = 0, onlyB = 0;
      for (let i = 0; i < bitsA.length; i++) {
        const o = i * 4;
        // darken background so overlays pop out
        px[o] *= 0.45; px[o + 1] *= 0.45; px[o + 2] *= 0.45;
        if (bitsA[i] && bitsB[i]) { both++; px[o] = 255; px[o + 1] = 255; px[o + 2] = 255; }
        else if (bitsA[i]) { onlyA++; px[o] = colA[0]; px[o + 1] = colA[1]; px[o + 2] = colA[2]; }
        else if (bitsB[i]) { onlyB++; px[o] = colB[0]; px[o + 1] = colB[1]; px[o + 2] = colB[2]; }
      }
      ctx.putImageData(img, 0, 0);
      $("st-agree-img").src = c.toDataURL("image/png");

      const pct = (v) => `${(v * 100).toFixed(2)}%`;
      const union = both + onlyA + onlyB;
      const iou = union ? both / union : 1;
      const dice = (2 * both + onlyA + onlyB) ? (2 * both) / (2 * both + onlyA + onlyB) : 1;
      const legendSw = (rgb) => `rgb(${rgb.join(",")})`;
      let rows;
      if (isGtRef) {
        const precision = both + onlyA ? both / (both + onlyA) : 0;
        const recall = both + onlyB ? both / (both + onlyB) : 0;
        $("st-agree-legend").innerHTML = `
          <span><i style="background:#fff"></i>${tr.agreeTP}</span>
          <span><i style="background:${legendSw(colA)}"></i>${tr.agreeFP}</span>
          <span><i style="background:${legendSw(colB)}"></i>${tr.agreeFN}</span>`;
        rows = [["Precision", pct(precision)], ["Recall", pct(recall)], ["F1 / Dice", pct(dice)], ["IoU", pct(iou)],
          [tr.agreeTP, both.toLocaleString() + " px"], [tr.agreeFP, onlyA.toLocaleString() + " px"], [tr.agreeFN, onlyB.toLocaleString() + " px"]];
      } else {
        $("st-agree-legend").innerHTML = `
          <span><i style="background:#fff"></i>${tr.agreeBoth}</span>
          <span><i style="background:${legendSw(colA)}"></i>${tr.agreeOnlyA(layerLabel(a))}</span>
          <span><i style="background:${legendSw(colB)}"></i>${tr.agreeOnlyB(layerLabel(b))}</span>`;
        rows = [["IoU", pct(iou)], ["Dice", pct(dice)],
          [tr.agreeBoth, both.toLocaleString() + " px"], [tr.agreeOnlyA(layerLabel(a)), onlyA.toLocaleString() + " px"], [tr.agreeOnlyB(layerLabel(b)), onlyB.toLocaleString() + " px"]];
      }
      $("st-agree-metrics").innerHTML = `
        <div class="fw-semibold mb-2">${esc(layerLabel(a))} vs ${esc(layerLabel(b))}</div>
        <div class="table-responsive border rounded">
          <table class="table table-sm table-vcenter st-table mb-0"><tbody>
            ${rows.map(([k, v]) => `<tr><td class="text-secondary">${esc(k)}</td><td class="text-end fw-semibold">${esc(v)}</td></tr>`).join("")}
          </tbody></table>
        </div>`;
    };

    $("st-agree-a").addEventListener("change", (e) => { state.agreeA = e.target.value; compute(); });
    $("st-agree-b").addEventListener("change", (e) => { state.agreeB = e.target.value; compute(); });
    exp.addEventListener("toggle", () => { if (exp.open) compute(); });
    if (wasOpen) { exp.open = true; compute(); }
  }

  function downloadBlob(content, filename, type) {
    const blob = new Blob([content], { type });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 0);
  }

  function wireExports(job, models, sample) {
    const base = sample ? sample.id : (job.report.filename || "scene").replace(/\.[^.]+$/, "");
    const jsonBtn = $("st-export-json");
    const csvBtn = $("st-export-csv");
    if (jsonBtn) jsonBtn.addEventListener("click", () => downloadBlob(JSON.stringify(job.report, null, 2), `${base}_report.json`, "application/json"));
    if (csvBtn) csvBtn.addEventListener("click", () => {
      const lines = ["model,cluster_id,area_ha,area_m2,n_pixels,centroid_x,centroid_y,bbox_x,bbox_y,bbox_w,bbox_h"];
      const push = (name, list) => (list || []).forEach((c, i) => lines.push([name, i + 1, c.area_ha, c.area_m2, c.n_pixels, c.centroid[0], c.centroid[1], ...c.bbox].join(",")));
      ["v3", "unet", "upernet"].forEach((k) => models[k] && push(MODEL_META[k].label, models[k].clusters));
      if (sample && sample.gt_clusters) push("Ground Truth", sample.gt_clusters);
      downloadBlob("\ufeff" + lines.join("\n"), `${base}_clusters.csv`, "text/csv;charset=utf-8");
    });
  }

  function initMiniMap() {
    if (state.miniMap || typeof L === "undefined" || !$("st-mini-map")) return;
    state.miniMap = L.map("st-mini-map", { zoomControl: false, attributionControl: false, center: [43, 12], zoom: 3 });
    L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", { maxZoom: 18 }).addTo(state.miniMap);
  }

  function updateMiniMap(meta) {
    initMiniMap();
    if (!state.miniMap) return;
    if (state.miniLayer) { state.miniMap.removeLayer(state.miniLayer); state.miniLayer = null; }
    const b = meta.bounds_wgs84;
    setText("st-mini-coords", meta.center_lat != null ? `${meta.center_lat.toFixed(4)}°, ${meta.center_lon.toFixed(4)}° · ${meta.crs || ""}` : "—");
    if (b && b.length === 4) {
      const bounds = [[b[1], b[0]], [b[3], b[2]]];
      state.miniLayer = L.rectangle(bounds, { color: "#ea580c", weight: 2, fillOpacity: 0.15 }).addTo(state.miniMap);
      setTimeout(() => {
        state.miniMap.invalidateSize();
        state.miniMap.fitBounds(bounds, { padding: [10, 10], maxZoom: 11 });
      }, 50);
    }
  }

  function renderGallery() {
    const el = $("st-gallery");
    if (!el) return;
    const valid = state.samples.filter((s) => !s.is_error_test);
    if (!IS_DEMO_MODE || !valid.length) { el.innerHTML = ""; return; }
    el.innerHTML = valid.map((s) => `
      <button type="button" class="st-thumb ${s.id === state.currentSampleId ? "active" : ""}" data-thumb="${s.id}" title="${esc(state.lang === "vi" ? s.title_vi : s.title_en)}">
        <img src="${bust(`./demo_cache/${s.id}/rgb.png`)}" alt="" loading="lazy" />
        <span class="st-thumb-label"><span>${esc(s.id.split("_")[0])}</span><span>${s.gt_ha} ha</span></span>
      </button>`).join("");
    el.querySelectorAll("[data-thumb]").forEach((b) => b.addEventListener("click", () => runSample(b.dataset.thumb)));
  }

  // ------------------------------------------------------------------
  // Samples & jobs
  // ------------------------------------------------------------------
  function renderSampleSelect() {
    const sel = $("st-sample-select");
    const valid = state.samples.filter((s) => !s.is_error_test);
    if (!valid.length) return;
    sel.innerHTML = valid.map((s) => {
      const title = state.lang === "vi" ? s.title_vi : s.title_en;
      return `<option value="${s.id}">${esc(s.id)} — ${esc(title)}</option>`;
    }).join("");
    if (state.currentSampleId) sel.value = state.currentSampleId;
    setText("st-sample-label", t().sampleLabel(valid.length));
    renderGallery();
  }

  function showResultMessage(kind, text) {
    $("st-result-area").innerHTML = `<div class="st-msg st-msg-${kind}"><i class="ti ${kind === "error" ? "ti-x" : "ti-loader"}"></i><div>${esc(text)}</div></div>`;
  }

  async function loadSamples() {
    if (IS_DEMO_MODE) {
      const { data } = await fetchJson("./demo_cache/index.json");
      state.samples = data.samples || [];
      await Promise.all(state.samples.filter((s) => !s.is_error_test).map(async (s) => {
        try {
          const { ok, data: rep } = await fetchJson(`./demo_cache/${s.id}/report.json`);
          if (ok) state.sampleReports[s.id] = rep;
        } catch {}
      }));
    } else {
      const [samplesRes, jobsRes] = await Promise.all([
        fetchJson(`${API_BASE}/samples`),
        fetchJson(`${API_BASE}/jobs`).catch(() => ({ ok: false, data: { jobs: [] } })),
      ]);
      state.samples = (samplesRes.data && samplesRes.data.samples) || [];
      if (jobsRes.ok && jobsRes.data && Array.isArray(jobsRes.data.jobs)) {
        state.history = jobsRes.data.jobs;
        renderJobsTable();
      }
    }
    renderSampleSelect();
    renderMapSceneList();
    plotAllMapFootprints();
    const first = state.samples.find((s) => !s.is_error_test);
    if (first) await runSample(first.id);
  }

  async function runSample(sampleId, forcedMode = null, forceRerun = false) {
    const sample = state.samples.find((s) => s.id === sampleId);
    state.currentSampleId = sampleId;
    document.querySelectorAll("#st-gallery [data-thumb]").forEach((b) => b.classList.toggle("active", b.dataset.thumb === sampleId));
    if ($("st-sample-select").value !== sampleId && sample && !sample.is_error_test) $("st-sample-select").value = sampleId;
    showPipelineError(null);

    if (IS_DEMO_MODE) {
      if (sample && sample.is_error_test) {
        setText("current-job-id", "demo-dlq-test");
        setPipelineStep("worker", true);
        showPipelineError(t().demoErrorMsg);
        state.history.unshift({ job_id: "demo-dlq-test", filename: sample.filename, status: "FAILED", model_mode: "all", burned_area_ha: null, alert_triggered: false });
        renderJobsTable();
        return;
      }
      showResultMessage("info", t().loading);
      const report = state.sampleReports[sampleId] || (await fetchJson(`./demo_cache/${sampleId}/report.json`)).data;
      state.sampleReports[sampleId] = report;
      const job = {
        job_id: `demo-${sampleId}`,
        status: "COMPLETED",
        sample_id: sampleId,
        filename: report.filename,
        rgb_url: `./demo_cache/${sampleId}/rgb.png`,
        mask_unet_url: `./demo_cache/${sampleId}/mask_unet.png`,
        mask_upernet_url: `./demo_cache/${sampleId}/mask_upernet.png`,
        mask_v3_url: `./demo_cache/${sampleId}/mask_v3.png`,
        report,
      };
      setText("current-job-id", job.job_id);
      setPipelineStep("done");
      state.history.unshift({ job_id: job.job_id, filename: report.filename, status: "COMPLETED", model_mode: "all", burned_area_ha: report.primary_area_ha, alert_triggered: report.alert_triggered, sample_id: sampleId });
      renderJobsTable();
      state.currentJob = job;
      renderResults();
      return;
    }

    // AWS Live: reuse latest COMPLETED job from DynamoDB instantly unless forceRerun is requested
    if (!forceRerun && sample && !sample.is_error_test) {
      const cached = state.history.find(
        (j) => j.status === "COMPLETED" && (j.sample_id === sampleId || j.filename === sample.filename)
      );
      if (cached) {
        try {
          if (state.pollTimer) clearInterval(state.pollTimer);
          showResultMessage("info", t().loading);
          const { ok, data: item } = await fetchJson(`${API_BASE}/jobs/${cached.job_id}`);
          if (ok && item.status === "COMPLETED" && item.report) {
            item.sample_id = item.sample_id || sampleId;
            setText("current-job-id", item.job_id);
            setPipelineStep("done");
            state.currentJob = item;
            renderResults();
            return;
          }
        } catch (err) {
          console.warn("Cached job fetch fallback to live run:", err);
        }
      }
    }

    // AWS Live: enqueue fresh inference on SQS -> Lambda Container (all 3 models)
    try {
      showResultMessage("info", t().running);
      setPipelineStep("upload");
      const { ok, data } = await fetchJson(`${API_BASE}/analyze-sample`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sample_id: sampleId, model_mode: forcedMode || "all" }),
      });
      if (!ok) throw new Error(data.error || "Failed to enqueue sample job");
      setText("current-job-id", data.job_id);
      setPipelineStep("sqs");
      pollJobStatus(data.job_id, sampleId);
    } catch (err) {
      setPipelineStep("upload", true);
      showPipelineError(err.message);
      showResultMessage("error", err.message);
    }
  }

  async function uploadFile(file, modelMode, progressBar) {
    if (!file) return;
    showPipelineError(null);
    if (IS_DEMO_MODE) {
      $("st-upload-msg").innerHTML = `<div class="st-msg st-msg-warn"><i class="ti ti-info-circle"></i><div>${esc(t().uploadDemo)}</div></div>`;
      showPipelineError(t().uploadDemo);
      return;
    }
    try {
      setPipelineStep("upload");
      showResultMessage("info", t().running);
      const { ok, data } = await fetchJson(`${API_BASE}/upload-url`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename: file.name, model_mode: modelMode }),
      });
      if (!ok) throw new Error(data.error || "Presign failed");
      setText("current-job-id", data.job_id);
      if (progressBar) progressBar.parentElement.classList.remove("d-none");
      await new Promise((resolve, reject) => {
        const xhr = new XMLHttpRequest();
        xhr.open("PUT", data.upload_url, true);
        xhr.setRequestHeader("Content-Type", "image/tiff");
        xhr.upload.onprogress = (e) => {
          if (e.lengthComputable && progressBar) progressBar.style.width = `${Math.round((e.loaded / e.total) * 100)}%`;
        };
        xhr.onload = () => (xhr.status >= 200 && xhr.status < 300 ? resolve() : reject(new Error(`S3 PUT failed: HTTP ${xhr.status}`)));
        xhr.onerror = () => reject(new Error("Network error uploading directly to S3"));
        xhr.send(file);
      });
      setPipelineStep("sqs");
      pollJobStatus(data.job_id, null);
    } catch (err) {
      setPipelineStep("upload", true);
      showPipelineError(err.message);
      showResultMessage("error", err.message);
    }
  }

  function pollJobStatus(jobId, sampleId) {
    if (state.pollTimer) clearInterval(state.pollTimer);
    const t0 = Date.now();
    const check = async () => {
      try {
        const elapsed = Math.max(1, Math.round((Date.now() - t0) / 1000));
        const { ok, data: item } = await fetchJson(`${API_BASE}/jobs/${jobId}`);
        if (!ok) throw new Error(item.error || "Failed to fetch job");
        if (item.status === "QUEUED" || item.status === "PENDING_UPLOAD") {
          setPipelineStep("sqs");
          showResultMessage("info", `${t().running} (${item.status} · ${elapsed}s)`);
        } else if (item.status === "PROCESSING") {
          setPipelineStep("worker");
          showResultMessage("info", `${t().running} (AWS Lambda ONNX · ${elapsed}s)`);
        } else if (item.status === "COMPLETED") {
          clearInterval(state.pollTimer);
          setPipelineStep("done");
          item.sample_id = item.sample_id || sampleId;
          state.currentJob = item;
          renderResults();
          refreshJobs();
        } else if (item.status === "FAILED") {
          clearInterval(state.pollTimer);
          setPipelineStep("worker", true);
          showPipelineError(item.error_message || "Worker processing failed");
          showResultMessage("error", item.error_message || "Worker processing failed");
          refreshJobs();
        }
      } catch (err) {
        clearInterval(state.pollTimer);
        setPipelineStep("worker", true);
        showPipelineError(err.message);
      }
    };
    check();
    state.pollTimer = setInterval(check, 2500);
  }

  // ------------------------------------------------------------------
  // Ops view
  // ------------------------------------------------------------------
  function setPipelineStep(activeStage, isError = false) {
    const order = ["upload", "sqs", "worker", "done"];
    const activeIdx = order.indexOf(activeStage);
    document.querySelectorAll("#pipeline-steps .step-item").forEach((el) => {
      const idx = order.indexOf(el.dataset.step);
      el.classList.remove("active", "text-danger", "text-success");
      if (isError && idx === activeIdx) el.classList.add("active", "text-danger");
      else if (activeStage === "done" || idx < activeIdx) el.classList.add("text-success");
      else if (idx === activeIdx) el.classList.add("active");
    });
  }

  function showPipelineError(msg) {
    const box = $("pipeline-error-box");
    if (!box) return;
    box.classList.toggle("d-none", !msg);
    box.textContent = msg || "";
  }

  async function refreshJobs() {
    if (IS_DEMO_MODE) { renderJobsTable(); return; }
    try {
      const { data } = await fetchJson(`${API_BASE}/jobs`);
      state.history = data.jobs || [];
      renderJobsTable();
    } catch (err) {
      console.warn("Failed to refresh jobs:", err);
    }
  }

  function renderJobsTable() {
    const tbody = $("ops-jobs-tbody");
    if (!tbody) return;
    if (!state.history.length) {
      tbody.innerHTML = `<tr><td colspan="6" class="text-center text-secondary py-4">—</td></tr>`;
      return;
    }
    tbody.innerHTML = state.history.slice(0, 15).map((j) => {
      const st = j.status === "COMPLETED" ? "bg-green-lt" : j.status === "FAILED" ? "bg-red-lt" : "bg-amber-lt";
      const areaTxt = typeof j.burned_area_ha === "number" ? `${j.burned_area_ha.toFixed(2)} ha` : "—";
      const sns = j.alert_triggered ? `<span class="badge bg-red-lt">ALERT</span>` : `<span class="badge bg-secondary-lt">OFF</span>`;
      const canOpen = j.status === "COMPLETED";
      return `<tr>
        <td class="text-truncate" style="max-width:200px;">${esc(j.filename || j.job_id)}</td>
        <td><span class="badge ${st}">${esc(j.status)}</span></td>
        <td>${esc((j.model_mode || "all").toUpperCase())}</td>
        <td>${areaTxt}</td>
        <td>${sns}</td>
        <td>${canOpen ? `<button type="button" data-open-job="${esc(j.job_id)}" data-open-sample="${esc(j.sample_id || "")}" class="btn btn-sm btn-outline-primary py-0 px-2">${t().inspect}</button>` : ""}</td>
      </tr>`;
    }).join("");
    tbody.querySelectorAll("button[data-open-job]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        switchView("inspector");
        if (IS_DEMO_MODE && btn.dataset.openSample) { await runSample(btn.dataset.openSample); return; }
        if (!IS_DEMO_MODE) {
          const { data: item } = await fetchJson(`${API_BASE}/jobs/${btn.dataset.openJob}`);
          if (item.status === "COMPLETED") { state.currentJob = item; renderResults(); }
        }
      });
    });
  }

  // ------------------------------------------------------------------
  // Map view
  // ------------------------------------------------------------------
  function renderMapSceneList() {
    const el = $("map-scene-list");
    if (!el) return;
    const valid = state.samples.filter((s) => !s.is_error_test && s.bounds_wgs84);
    el.innerHTML = valid.map((s) => {
      const title = state.lang === "vi" ? s.title_vi : s.title_en;
      const rep = state.sampleReports[s.id];
      const unetHa = rep && rep.models && rep.models.unet ? `${rep.models.unet.area_ha.toFixed(1)} ha` : `GT ${s.gt_ha} ha`;
      const alert = rep ? rep.alert_triggered : s.gt_ha >= 10;
      return `<button type="button" data-map-sample="${s.id}" class="list-group-item list-group-item-action py-2 px-2">
        <div class="d-flex justify-content-between align-items-center gap-2">
          <span class="small fw-semibold text-truncate">${esc(title)}</span>
          <span class="badge ${alert ? "bg-red-lt" : "bg-green-lt"} wf-mono">${unetHa}</span>
        </div>
        <div class="text-secondary wf-mono" style="font-size:0.72rem;">${s.center_lat.toFixed(3)}°, ${s.center_lon.toFixed(3)}°</div>
      </button>`;
    }).join("");
    el.querySelectorAll("button[data-map-sample]").forEach((b) => b.addEventListener("click", () => focusMapSample(b.dataset.mapSample)));
  }

  function initFullMap() {
    if (state.fullMap || typeof L === "undefined") return;
    state.fullMap = L.map("full-leaflet-map", { center: [43, 12], zoom: 4 });
    const imagery = L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", { maxZoom: 18, attribution: "Esri World Imagery" });
    const streets = L.tileLayer("https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png", { maxZoom: 18, attribution: "CartoDB" });
    imagery.addTo(state.fullMap);
    L.control.layers({ Satellite: imagery, Map: streets }, null, { position: "topright" }).addTo(state.fullMap);
    plotAllMapFootprints();
  }

  function plotAllMapFootprints() {
    if (!state.fullMap) return;
    Object.values(state.mapLayersById).forEach((e) => state.fullMap.removeLayer(e.grp));
    state.mapLayersById = {};
    state.mapAllBounds = [];
    state.samples.filter((s) => !s.is_error_test && s.bounds_wgs84).forEach((s) => {
      const b = s.bounds_wgs84;
      const bounds = [[b[1], b[0]], [b[3], b[2]]];
      state.mapAllBounds.push(bounds[0], bounds[1]);
      const rep = state.sampleReports[s.id];
      const alert = rep ? rep.alert_triggered : s.gt_ha >= 10;
      const color = alert ? "#dc2626" : "#16a34a";
      const val = (k) => (rep && rep.models && rep.models[k] ? `${rep.models[k].area_ha.toFixed(2)} ha` : "—");
      const popup = `<div style="min-width:210px;font-size:12px;">
        <div style="font-weight:700;margin-bottom:4px;">${s.id}</div>
        <div>Copernicus GT: <b>${s.gt_ha} ha</b></div>
        <div>U-Net: <b>${val("unet")}</b></div>
        <div>UPerNet: <b>${val("upernet")}</b></div>
        <div>Baseline V3: <b>${val("v3")}</b></div>
        <button type="button" onclick="window.__inspectSample('${s.id}')" class="btn btn-sm btn-primary w-100 mt-2">${t().inspect}</button>
      </div>`;
      const rect = L.rectangle(bounds, { color, weight: 2.5, fillOpacity: 0.18 }).bindPopup(popup);
      const marker = L.marker([s.center_lat, s.center_lon]).bindPopup(popup);
      state.mapLayersById[s.id] = { grp: L.featureGroup([rect, marker]).addTo(state.fullMap), bounds, marker };
    });
    if (state.mapAllBounds.length) state.fullMap.fitBounds(state.mapAllBounds, { padding: [40, 40], maxZoom: 6 });
  }

  function focusMapSample(id) {
    initFullMap();
    const e = state.mapLayersById[id];
    if (e && state.fullMap) {
      state.fullMap.fitBounds(e.bounds, { padding: [50, 50], maxZoom: 12 });
      e.marker.openPopup();
    }
  }

  window.__inspectSample = async (id) => {
    switchView("inspector");
    $("st-source-sample").classList.remove("d-none");
    $("st-source-upload").classList.add("d-none");
    document.querySelector('input[name="st-source"][value="sample"]').checked = true;
    state.source = "sample";
    await runSample(id);
  };

  async function loadBenchmarkTable() {
    if (!IS_DEMO_MODE) return;
    try {
      const { ok, data: b } = await fetchJson("./demo_cache/benchmark_report.json");
      if (!ok) return;
      $("bench-onnx-tbody").innerHTML = [["U-Net (31.04M)", b.unet], ["UPerNet RN50 (37.31M)", b.upernet]]
        .filter(([, m]) => Boolean(m))
        .map(([label, m]) => `<tr>
          <td class="fw-semibold">${label}</td>
          <td>${m.pytorch_checkpoint_mb} MB → <b>${m.onnx_model_mb} MB</b></td>
          <td>${m.max_abs_diff_overall.toExponential(2)}</td>
          <td>${m.mask_pixel_agreement_pct}%</td>
          <td>${m.pytorch_cpu_batch1_ms} ms → <b>${m.onnx_cpu_batch8_ms} ms</b> (${m.speedup_factor}×)</td>
        </tr>`).join("");
    } catch {}
  }

  // ------------------------------------------------------------------
  // Wiring
  // ------------------------------------------------------------------
  document.querySelectorAll(".wf-nav-tab").forEach((b) => b.addEventListener("click", () => switchView(b.dataset.view)));
  $("btn-lang-vi").addEventListener("click", () => { state.lang = "vi"; applyLanguage(); });
  $("btn-lang-en").addEventListener("click", () => { state.lang = "en"; applyLanguage(); });
  $("btn-theme-toggle").addEventListener("click", () => applyTheme(state.theme === "light" ? "dark" : "light"));

  document.querySelectorAll('input[name="st-source"]').forEach((r) => r.addEventListener("change", () => {
    state.source = r.value;
    $("st-source-sample").classList.toggle("d-none", state.source !== "sample");
    $("st-source-upload").classList.toggle("d-none", state.source !== "upload");
    if (state.source === "sample" && state.currentSampleId) runSample(state.currentSampleId);
    if (state.source === "upload") $("st-result-area").innerHTML = `<div class="st-caption">—</div>`;
  }));

  $("st-model-select").addEventListener("change", (e) => {
    state.model = e.target.value;
    if (state.currentJob) renderResults();
  });
  $("st-toggle-labels").addEventListener("change", (e) => {
    state.showLabels = e.target.checked;
    if (state.currentJob) renderResults();
  });
  $("st-sample-select").addEventListener("change", (e) => runSample(e.target.value));

  $("st-opacity").addEventListener("input", (e) => {
    state.opacity = parseFloat(e.target.value);
    setText("st-opacity-val", `${Math.round(state.opacity * 100)}%`);
    if (state.currentJob) renderResults();
  });
  document.querySelectorAll("#st-display-seg [data-display]").forEach((b) => b.addEventListener("click", () => {
    state.display = b.dataset.display;
    document.querySelectorAll("#st-display-seg [data-display]").forEach((x) => x.classList.toggle("active", x === b));
    if (state.currentJob) renderResults();
  }));

  $("st-file-input").addEventListener("change", (e) => {
    state.stFile = e.target.files[0] || null;
    $("st-btn-upload").disabled = !state.stFile;
    $("st-upload-msg").innerHTML = "";
    if (state.stFile) setText("st-file-name", t().uploadOk(state.stFile.name, (state.stFile.size / 1048576).toFixed(2)));
  });
  $("st-btn-upload").addEventListener("click", () => uploadFile(state.stFile, "all", document.querySelector("#st-upload-progress .progress-bar")));

  // Ops view controls
  $("file-input").addEventListener("change", (e) => {
    state.opsFile = e.target.files[0] || null;
    $("btn-upload-analyze").disabled = !state.opsFile;
    const info = $("selected-file-info");
    info.classList.toggle("d-none", !state.opsFile);
    if (state.opsFile) info.textContent = `${state.opsFile.name} (${(state.opsFile.size / 1048576).toFixed(2)} MB)`;
  });
  $("btn-upload-analyze").addEventListener("click", () => {
    const mode = $("select-ops-model").value;
    $("upload-progress-wrap").classList.remove("d-none");
    uploadFile(state.opsFile, mode, $("upload-progress-bar"));
  });
  $("btn-refresh-jobs").addEventListener("click", refreshJobs);
  $("btn-run-dlq-test").addEventListener("click", () => runSample("INVALID_3BAND_TEST", "all"));
  $("btn-map-fit-all").addEventListener("click", () => {
    if (state.fullMap && state.mapAllBounds.length) state.fullMap.fitBounds(state.mapAllBounds, { padding: [40, 40], maxZoom: 6 });
  });

  window.addEventListener("resize", () => { if (state.activeView === "inspector") resizePlots(); });

  // Boot
  applyLanguage();
  loadSamples();
  loadBenchmarkTable();
})();
