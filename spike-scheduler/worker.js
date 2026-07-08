// Cloudflare Worker: triggers GitHub Actions workflows on a NY-local schedule.
//
// Cloudflare crons are UTC-only and DST-unaware. To run reliably at the same
// NY-local time year-round we schedule TWO crons per slot (one for EDT, one
// for EST) and guard at runtime: only proceed if NY local time matches the
// intended slot. The "wrong" cron of each pair fires but bails immediately.
//
// Holiday-aware: weekday slots also skip on NYSE market holidays so we don't
// run predictions / trades / validation when the market is closed.
//
// Target slots:
//   - Mon-Fri 9:15 AM ET  -> daily_trade.yml          (skipped on NYSE holidays)
//   - Mon-Fri 10:00 AM ET -> daily_trade_delayed.yml  (skipped on NYSE holidays)
//   - Mon-Fri 3:55 PM ET  -> daily_validate.yml       (skipped on NYSE holidays; EOD close before bell)
//   - Saturday 8:00 AM ET -> weekly_validate.yml      (always; heavy OOS validation)
//   - Sunday  7:00 AM ET  -> retrain.yml              (bi-weekly; even ISO weeks only)
//
// Manual trigger (bypasses holiday + DST guards):
//   curl 'https://spike-scheduler.<subdomain>.workers.dev/?workflow=daily_trade.yml'

// NYSE full-closure holidays. Update annually — official calendar:
// https://www.nyse.com/markets/hours-calendars
const MARKET_HOLIDAYS = new Set([
  // 2026
  "2026-01-01",  // New Year's Day
  "2026-01-19",  // MLK Day
  "2026-02-16",  // Presidents Day
  "2026-04-03",  // Good Friday
  "2026-05-25",  // Memorial Day
  "2026-06-19",  // Juneteenth
  "2026-07-03",  // Independence Day observed (Jul 4 is Saturday)
  "2026-09-07",  // Labor Day
  "2026-11-26",  // Thanksgiving
  "2026-12-25",  // Christmas
  // 2027
  "2027-01-01",  // New Year's Day
  "2027-01-18",  // MLK Day
  "2027-02-15",  // Presidents Day
  "2027-03-26",  // Good Friday
  "2027-05-31",  // Memorial Day
  "2027-06-18",  // Juneteenth observed (Jun 19 is Saturday)
  "2027-07-05",  // Independence Day observed (Jul 4 is Sunday)
  "2027-09-06",  // Labor Day
  "2027-11-25",  // Thanksgiving
  "2027-12-24",  // Christmas observed (Dec 25 is Saturday)
]);

function nyParts(date) {
  const fmt = new Intl.DateTimeFormat("en-US", {
    timeZone: "America/New_York",
    weekday: "short",
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  });
  const map = {};
  for (const p of fmt.formatToParts(date)) map[p.type] = p.value;
  return {
    weekday: map.weekday,                            // "Mon", ..., "Sun"
    date: `${map.year}-${map.month}-${map.day}`,     // "2026-05-25"
    hour: parseInt(map.hour, 10) % 24,               // % 24 handles en-US "24" at midnight
    minute: parseInt(map.minute, 10),
  };
}

function getISOWeek(dateStr) {
  // dateStr: "YYYY-MM-DD" in NY local calendar
  const d = new Date(dateStr + "T12:00:00Z");
  const day = d.getUTCDay() || 7;
  d.setUTCDate(d.getUTCDate() + 4 - day);
  const yearStart = new Date(Date.UTC(d.getUTCFullYear(), 0, 1));
  return Math.ceil((((d - yearStart) / 86400000) + 1) / 7);
}

function resolveWorkflow(ny) {
  const isWeekday = ["Mon", "Tue", "Wed", "Thu", "Fri"].includes(ny.weekday);
  if (ny.weekday === "Sun" && ny.hour === 7 && ny.minute === 0) {
    return "retrain.yml";
  }
  if (ny.weekday === "Sat" && ny.hour === 8 && ny.minute === 0) {
    return "weekly_validate.yml";
  }
  if (isWeekday && ny.hour === 9 && ny.minute === 15) {
    return "daily_trade.yml";
  }
  if (isWeekday && ny.hour === 10 && ny.minute === 0) {
    return "daily_trade_delayed.yml";
  }
  if (isWeekday && ny.hour === 15 && ny.minute === 55) {
    return "daily_validate.yml";
  }
  return null;
}

async function dispatchWorkflow(env, workflow) {
  const { GITHUB_TOKEN, GITHUB_OWNER, GITHUB_REPO } = env;
  const url = `https://api.github.com/repos/${GITHUB_OWNER}/${GITHUB_REPO}/actions/workflows/${workflow}/dispatches`;
  return fetch(url, {
    method: "POST",
    headers: {
      "Authorization": `Bearer ${GITHUB_TOKEN}`,
      "Accept": "application/vnd.github.v3+json",
      "User-Agent": "spike-scheduler-worker",
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ ref: "main" }),
  });
}

export default {
  async scheduled(event, env, _ctx) {
    const ny = nyParts(new Date(event.scheduledTime));
    const workflow = resolveWorkflow(ny);
    const stamp = `${ny.weekday} ${ny.date} ${String(ny.hour).padStart(2, "0")}:${String(ny.minute).padStart(2, "0")} ET`;

    if (!workflow) {
      console.log(`⏭  Skip — ${stamp} does not match any target slot (DST guard).`);
      return;
    }

    // Skip weekday market-day workflows on NYSE holidays. Sunday retrain and
    // Saturday weekly validation run regardless (historical / OOS data only).
    if (workflow !== "retrain.yml" && workflow !== "weekly_validate.yml" && MARKET_HOLIDAYS.has(ny.date)) {
      console.log(`⏭  Skip — ${stamp} is a US market holiday; not dispatching ${workflow}.`);
      return;
    }

    // Bi-weekly retrain: only on even ISO weeks (anchor week 1 of 2026).
    if (workflow === "retrain.yml") {
      const isoWeek = getISOWeek(ny.date);
      if (isoWeek % 2 !== 0) {
        console.log(`⏭  Skip retrain — odd ISO week ${isoWeek} (bi-weekly cadence).`);
        return;
      }
    }

    const response = await dispatchWorkflow(env, workflow);
    if (response.status === 204) {
      console.log(`✅ Triggered ${workflow} at ${stamp}`);
    } else {
      const text = await response.text();
      console.error(`❌ Failed to trigger ${workflow}: ${response.status} ${text}`);
    }
  },

  async fetch(request, env) {
    const url = new URL(request.url);
    const workflow = url.searchParams.get("workflow") || "daily_trade.yml";
    const response = await dispatchWorkflow(env, workflow);

    if (response.status === 204) {
      return new Response(`✅ Triggered ${workflow}`, { status: 200 });
    }
    const text = await response.text();
    return new Response(`❌ Failed: ${response.status} ${text}`, { status: 500 });
  },
};
