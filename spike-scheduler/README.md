# spike-scheduler

Cloudflare Worker that triggers Spike Predictor GitHub Actions on a NY-time schedule.

## Deploy

```bash
# Re-authenticate if you see "Authentication error [code: 10000]"
wrangler login

# Or use an API token with Workers Scripts Edit permission:
# export CLOUDFLARE_API_TOKEN=...

cd ~/spike-scheduler
wrangler deploy
```

`account_id` is set in `wrangler.toml` so wrangler does not need to auto-discover it.

## Cron slots (5/5 free tier)

| Schedule | Workflow |
|----------|----------|
| Mon–Fri 9:15 AM ET | `daily_trade.yml` |
| Mon–Fri 10:00 AM ET | `daily_trade_delayed.yml` |
| Mon–Fri 4:30 PM ET | `daily_validate.yml` (includes EOD close) |
| Saturday 8:00 AM ET | `weekly_validate.yml` |
| Sunday 7:00 AM ET | `retrain.yml` (bi-weekly, even ISO weeks only) |

Manual trigger:

```bash
curl 'https://spike-scheduler.<your-subdomain>.workers.dev/?workflow=daily_trade.yml'
```

## Secrets

Set in Cloudflare dashboard → Workers → spike-scheduler → Settings → Variables:

- `GITHUB_TOKEN` — PAT with `actions:write` on `theclickbaiter1/Spike-Predictor`
