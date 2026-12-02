"use strict";

(() => {
  const $ = (id) => document.getElementById(id);
  const apiRoot = "/api/evaluations";
  const stateLabels = {pending: "待执行", running: "执行中", completed: "已完成", failed: "执行失败", cancelled: "已取消", interrupted: "执行中断，可恢复"};
  let selected = null;
  let offset = 0;
  let loading = false;
  let resultGeneration = 0;
  let lastRuns = "";

  function message(text, error = false) {
    $("message").textContent = text;
    $("message").dataset.error = String(error);
  }

  async function request(path, options) {
    const response = options
      ? await window.portalSecurity.fetchWithCsrf(apiRoot + path, options)
      : await fetch(apiRoot + path, {cache: "no-store", credentials: "same-origin"});
    if (response.status === 401) { window.location.assign("/login"); throw new Error("登录已过期"); }
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "请求失败，请检查参数后重试");
    return data;
  }

  function element(tag, text) {
    const node = document.createElement(tag);
    node.textContent = text;
    return node;
  }

  async function action(button, work) {
    button.disabled = true;
    try { await work(); } catch (error) { message(error.message, true); }
    finally { button.disabled = false; }
  }

  async function loadRuns() {
    if (loading) return;
    loading = true;
    try {
      const runs = await request("");
      const signature = JSON.stringify(runs);
      if (signature === lastRuns) return;
      lastRuns = signature;
      $("runs").replaceChildren();
      const previous = [$("before").value, $("after").value];
      $("before").replaceChildren(); $("after").replaceChildren();
      for (const run of runs) {
        const row = document.createElement("tr");
        const title = element("td", run.id.slice(0, 12));
        title.append(element("small", `${run.config.mode} · ${run.config.doc_type} · ${run.config.quality_type}`));
        row.append(title, element("td", stateLabels[run.state] || run.state));
        const progress = element("td", `${run.summary.completed} / ${run.summary.total}`);
        const bar = document.createElement("progress");
        bar.max = run.summary.total; bar.value = run.summary.completed; bar.setAttribute("aria-label", "已处理样本");
        progress.append(bar);
        row.append(progress, element("td", `${(run.summary.sample_exact_accuracy * 100).toFixed(1)}%`), element("td", run.summary.errors));
        const actions = document.createElement("td");
        function button(label, callback) {
          const node = element("button", label); node.type = "button";
          node.addEventListener("click", () => action(node, callback)); actions.append(node);
        }
        if (run.state === "running") {
          button("取消", async () => { await request(`/${run.id}/cancel`, {method: "POST"}); message("已请求取消，正在停止执行。"); });
        } else if (run.state !== "completed" || run.summary.errors) {
          button(run.state === "pending" ? "开始执行" : "恢复 / 重试", async () => {
            const result = await request(`/${run.id}/start?retry_errors=true`, {method: "POST"});
            message(result.dispatch === "accepted" ? "任务已启动。" : "启动请求已提交，请刷新确认状态。");
            await loadRuns();
          });
        }
        button("查看结果", async () => {
          selected = run.id; offset = 0; resultGeneration += 1;
          $("results").replaceChildren(); $("selected-run").textContent = `任务 ${run.id}`;
          await loadResults();
        });
        row.append(actions); $("runs").append(row);
        if (run.state === "completed") {
          for (const id of ["before", "after"]) {
            const option = element("option", `${run.id.slice(0, 12)} · ${run.config.mode}`);
            option.value = run.id; $(id).append(option);
          }
        }
      }
      ["before", "after"].forEach((id, index) => {
        if ([...$(id).options].some((option) => option.value === previous[index])) $(id).value = previous[index];
      });
      if (!runs.length) {
        const row = document.createElement("tr"); const cell = element("td", "还没有评测任务。先创建一次离线回放，验证当前解析器。");
        cell.colSpan = 6; row.append(cell); $("runs").append(row);
      }
    } finally { loading = false; }
  }

  async function loadResults() {
    const generation = resultGeneration;
    const data = await request(`/${selected}/results?offset=${offset}&limit=50`);
    if (generation !== resultGeneration) return;
    for (const row of data.items) {
      const details = document.createElement("details");
      const status = {passed: "完全匹配", mismatch: "字段不匹配", error: "执行异常"}[row.status] || row.status;
      details.append(element("summary", `${status} · ${row.image_path}`), element("pre", JSON.stringify(row, null, 2)));
      $("results").append(details);
    }
    offset += data.items.length; $("more").hidden = offset >= data.total;
    if (!data.total) $("results").append(element("p", "暂无已保存结果。任务执行后可重新查看。"));
  }

  $("create-form").addEventListener("submit", (event) => {
    event.preventDefault();
    action(event.submitter, async () => {
      const payload = Object.fromEntries(new FormData(event.currentTarget)); payload.limit = Number(payload.limit);
      await request("", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)});
      message("任务已创建，点击“开始执行”运行。"); await loadRuns();
    });
  });
  $("compare-form").addEventListener("submit", (event) => {
    event.preventDefault();
    action(event.submitter, async () => {
      const result = await request(`/compare?before=${encodeURIComponent($("before").value)}&after=${encodeURIComponent($("after").value)}`);
      $("comparison-details").hidden = false; $("comparison").textContent = JSON.stringify(result, null, 2);
      const labels = {regressions: "新增失败", fixes: "已修复", stable_pass: "持续正确", stable_failure: "持续失败", execution_errors: "执行错误"};
      $("comparison-summary").textContent = Object.entries(result.counts).map(([key, count]) => `${labels[key]} ${count}`).join(" · ") + ` · 字段退化 ${result.field_regressions.length}`;
      message(result.gate_passed ? "对比完成：未发现新增退化或执行错误。" : "对比完成：存在退化或执行错误，请查看明细。", !result.gate_passed);
    });
  });
  $("refresh").addEventListener("click", () => action($("refresh"), async () => { await loadRuns(); message("任务状态已刷新。"); }));
  $("more").addEventListener("click", () => action($("more"), loadResults));
  loadRuns().then(() => message("就绪。默认离线回放，可直接开始验证。")).catch((error) => message(error.message, true));
  setInterval(() => { if (!document.hidden) loadRuns().catch((error) => message(error.message, true)); }, 5000);
})();
