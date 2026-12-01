# Setting up the Flood Risk dashboard on your own accounts

This repository has the full app. Three accounts are needed, all free:
**GitHub** (this repo), **Google AI Studio** (the Gemini key for the assistant) and **Streamlit Community Cloud**
(hosts the website). It takes about 15 minutes.

Never paste the Gemini key into a file in this repository, a chat or an email. It only goes into Streamlit's
**Secrets** box (step 3).

---

## 1. GitHub: turn on the automatic jobs

The repo has two automatic jobs in `.github/workflows/`:

| Job | What it does | When |
|---|---|---|
| Daily data update | Fetches rain, river flow and JPS river levels, scores the risk, commits the new data | 08:30 and 20:30 Malaysia time |
| Keep app awake | Visits the website so Streamlit does not put it to sleep | every 4 hours |

1. Open the repo on GitHub, then the **Actions** tab.
2. If GitHub asks, click **I understand my workflows, go ahead and enable them**.
3. Click **Daily data update** on the left, then **Run workflow**, then **Run workflow** again.
   After about 2 minutes it should show a green tick, and a new "Daily data update" commit appears.
   - If it fails at the push step: **Settings → Actions → General → Workflow permissions →
     Read and write permissions → Save**, then run it again.

Leave **Keep app awake** for now. It needs the website address from step 3.

## 2. Google AI Studio: create the Gemini API key

1. Go to <https://aistudio.google.com> and sign in with your Google account.
2. Click **Get API key** (left menu), then **Create API key**. Let it create a new project if it asks.
3. Copy the key (it starts with `AIza…`). Keep the tab open; you need it in step 3.

The free tier is enough for this app. The assistant uses `gemini-3.1-flash-lite` (answers in about 2 seconds)
and switches to another model by itself if that one is not available for your key.

## 3. Streamlit Community Cloud: publish the website

1. Go to <https://share.streamlit.io> and click **Continue with GitHub**. Sign in with the GitHub account that
   owns this repo and allow access.
2. Click **Create app**, then **Deploy a public app from GitHub**.
3. Fill in:
   - **Repository:** `maheshsivakandan-cloud/MAHESH`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **App URL:** pick a name, e.g. `malaysia-flood-risk`. (`malaysia-flood-risk-dashboard` is already taken
     by the earlier copy.)
4. Open **Advanced settings**:
   - **Python version:** 3.12
   - **Secrets:** paste this one line, with your key in place of the placeholder:
     ```toml
     GEMINI_API_KEY = "paste-your-key-here"
     ```
   - Click **Save**.
5. Click **Deploy**. The first build takes 3–5 minutes.

To change the key later: open the app at share.streamlit.io, then **⋮ → Settings → Secrets**.

## 4. Point the keep-awake job at your website

1. Copy the website address, e.g. `https://malaysia-flood-risk.streamlit.app/`.
2. On GitHub: **Settings → Secrets and variables → Actions → Variables tab → New repository variable**.
   - **Name:** `APP_URL`
   - **Value:** your website address
3. **Actions → Keep app awake → Run workflow.** It should finish with a green tick and the line
   `App is up: https://…` in its log.

## 5. Check it works

- The **Dashboard** page shows the map and the **JPS river levels** panel.
- **Ask the assistant** (top of the page): try *"Which districts flood most often?"*. It should answer within a few
  seconds. If it says the key isn't valid, check the Secrets text in step 3.4: the key must be inside the quotes.
- The next morning, the Actions tab should show a scheduled **Daily data update** run with a green tick.

## Good to know

- Each daily-data commit makes Streamlit redeploy the app by itself. Nothing needs to be done by hand.
- GitHub pauses scheduled jobs in a repository with no activity for 60 days. The daily commits normally count
  as activity, but if a job ever shows as disabled, open it in the Actions tab and click **Enable workflow**.
- New floods from 2025 onwards are only counted once they are added, with a source, to
  `app_data/recent_flood_reports.csv`. JPS river levels on the site are live in the meantime.
- Running it on your own computer (for debugging only): `pip install -r requirements.txt`, copy
  `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`, put the key in it, then `streamlit run app.py`.
  `secrets.toml` is ignored by git, so it is never uploaded.
