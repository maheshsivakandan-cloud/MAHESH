# Setting up the Flood Risk dashboard on your own accounts

The GitHub side is already done: the data jobs run in this repository, and the first one has finished
successfully. Two things are left, and only the repository owner can do them because they use the owner's own
logins: a **Gemini key** (Google AI Studio) and the **website** (Streamlit Community Cloud). Both are free and take
about 10 minutes.

Never paste the Gemini key into a file in this repository, a chat or an email. It only goes into Streamlit's
**Secrets** box (step 2).

---

## 1. Google AI Studio: create the Gemini API key

1. Go to <https://aistudio.google.com> and sign in with your Google account.
2. Click **Get API key** (left menu), then **Create API key**. Let it create a new project if it asks.
3. Copy the key (it starts with `AIza…`). Keep the tab open; you need it in step 2.

The free tier is enough for this app. The assistant uses `gemini-3.1-flash-lite` (answers in about 2 seconds)
and switches to another model by itself if that one is not available for your key.

## 2. Streamlit Community Cloud: publish the website

1. Go to <https://share.streamlit.io> and click **Continue with GitHub**. Sign in with the GitHub account that
   owns this repository and allow access.
2. Click **Create app**, then **Deploy a public app from GitHub**.
3. Fill in:
   - **Repository:** `maheshsivakandan-cloud/MAHESH`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **App URL:** `malaysia-flood-risk`. The keep-awake job is already set to this address.
     If Streamlit says the name is taken, pick another and see "If you used a different App URL" below.
4. Open **Advanced settings**:
   - **Python version:** 3.12
   - **Secrets:** paste this one line, with your key in place of the placeholder:
     ```toml
     GEMINI_API_KEY = "paste-your-key-here"
     ```
   - Click **Save**.
5. Click **Deploy**. The first build takes 3–5 minutes.

To change the key later: open the app at share.streamlit.io, then **⋮ → Settings → Secrets**.

## 3. Check it works

- The **Dashboard** page shows the map and the **JPS river levels** panel.
- **Ask the assistant** (top of the page): try *"Which districts flood most often?"*. It should answer within a few
  seconds. If it says the key isn't valid, check the Secrets text in step 2.4: the key must be inside the quotes.

---

## What runs by itself

| Job (GitHub **Actions** tab) | What it does | When |
|---|---|---|
| Daily data update | Fetches rain, river flow and JPS river levels, scores the risk, commits the new data | 08:30 and 20:30 Malaysia time |
| Keep app awake | Visits the website so Streamlit does not put it to sleep | every 4 hours |

- Each daily-data commit makes Streamlit redeploy the app by itself. Nothing needs to be done by hand.
- GitHub pauses scheduled jobs in a repository with no activity for 60 days. The daily commits normally count as
  activity, but if a job ever shows as disabled, open it in the Actions tab and click **Enable workflow**.
- New floods from 2025 onwards are only counted once they are added, with a source, to
  `app_data/recent_flood_reports.csv`. JPS river levels on the site are live in the meantime.

## If you used a different App URL

Either tell the collaborator who set this up the new address, so they can change it in
`.github/workflows/keep-awake.yml`, or set it yourself: **Settings → Secrets and variables → Actions →
Variables → New repository variable**, name `APP_URL`, value e.g. `https://your-name.streamlit.app/`.
Then **Actions → Keep app awake → Run workflow** should end with `App is up: https://…` in its log.

## Running it on your own computer (debugging only)

`pip install -r requirements.txt`, copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`, put the
key in it, then `streamlit run app.py`. `secrets.toml` is ignored by git, so it is never uploaded.
