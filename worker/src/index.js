// 時計役：5分ごとに起動し、日本時間の予定表で「この5分の間に来た予定」のワークフローを GitHub で起動する。
// 本番の回は GitHub 側の定時も予備として残す（同じ回が2つ来ても、各ワークフローの順番待ち・「済んでいれば何もしない」で重ならない）。
const REPO = "souten2595/boatrace-yosou";

// [日本時間 HH:MM, ワークフローのファイル, 入力（関数なら起動時に作る）]
const PLAN = [
  ["00:30", "backfill-before.yml", { limit: "" }],
  ["01:10", "oriten.yml", { limit: "" }],
  ["04:30", "backfill-before.yml", { limit: "" }],
  ["06:47", "program.yml", {}],
  ["07:45", "live.yml", { until: "auto" }],
  ["08:13", "picks.yml", { mode: "loop", until: "auto" }],
  ["09:17", "collect.yml", (d) => { const y = jstDate(d, -1); return { start: y, end: y }; }],
  ["13:17", "picks.yml", { mode: "loop", until: "auto" }],
  ["13:40", "live.yml", { until: "auto" }],
  ["18:23", "picks.yml", { mode: "loop", until: "auto" }],
  ["19:25", "live.yml", { until: "auto" }],
  ["21:50", "oriten-today.yml", {}],
];

function jst(d) { return new Date(d.getTime() + 9 * 3600 * 1000); }
function jstDate(d, addDays = 0) {
  const j = jst(new Date(d.getTime() + addDays * 86400 * 1000));
  return j.toISOString().slice(0, 10);
}
function minuteOfDay(hhmm) { const [h, m] = hhmm.split(":").map(Number); return h * 60 + m; }

// この起動が受け持つ5分（前の起動の時刻より後〜今回の時刻まで）に入る予定
function due(now) {
  const j = jst(now);
  const cur = j.getUTCHours() * 60 + j.getUTCMinutes();
  const prev = cur - 5;
  return PLAN.filter(([t]) => {
    const m = minuteOfDay(t);
    return prev < 0 ? (m > prev + 1440 || m <= cur) : (m > prev && m <= cur);
  });
}

async function dispatch(env, file, inputs) {
  const token = (env.DISPATCH_TOKEN || "").trim();
  const r = await fetch(`https://api.github.com/repos/${REPO}/actions/workflows/${file}/dispatches`, {
    method: "POST",
    headers: {
      "Authorization": `Bearer ${token}`,
      "Accept": "application/vnd.github+json",
      "User-Agent": "kuro-clock",
      "X-GitHub-Api-Version": "2022-11-28",
    },
    body: JSON.stringify({ ref: "main", inputs }),
  });
  const ok = r.status === 204;
  console.log(`${file} ${JSON.stringify(inputs)} -> ${r.status}${ok ? "" : " " + (await r.text()).slice(0, 200)}`);
  return ok;
}

export default {
  async scheduled(event, env, ctx) {
    const now = new Date(event.scheduledTime);
    if (env.DRY === "1") {
      const j = jst(now);
      if (j.getUTCMinutes() >= 0 && j.getUTCMinutes() < 5) {
        // テストモード：毎時（0〜5分の回）に clock-ping を起動。予定表で本番なら何を起動したかも渡す
        const would = PLAN.filter(([t]) => t.slice(0, 2) === String(j.getUTCHours()).padStart(2, "0")).map(([t, f]) => `${t} ${f}`).join(", ");
        await dispatch(env, "clock-ping.yml", { at: j.toISOString().slice(0, 16), would: would || "-" });
      }
      return;
    }
    for (const [t, file, inp] of due(now)) {
      const inputs = typeof inp === "function" ? inp(now) : inp;
      let ok = await dispatch(env, file, inputs);
      if (!ok) { await new Promise((s) => setTimeout(s, 3000)); ok = await dispatch(env, file, inputs); }
    }
  },
};
