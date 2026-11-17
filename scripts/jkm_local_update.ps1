# Logs JKM InfoBencana flood relief centres from this PC and pushes the result to GitHub.
# The JKM site does not answer GitHub's servers, so this part of the daily update runs here instead.
# Started by the Windows scheduled task "Flood dashboard - JKM check" (08:00 and 20:00, or at the next
# log-on if the PC was off). The GitHub Action's next run then uses the new JKM rows for flood days.
# Log: jkm_local_update.log in the project folder (not committed).
$ErrorActionPreference = "Continue"
$project = Split-Path -Parent $PSScriptRoot
$log = Join-Path $project "jkm_local_update.log"
Set-Location $project

function Log($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg" | Out-File -Append -Encoding utf8 $log }

Log "start"
git pull --rebase --autostash -q 2>&1 | ForEach-Object { Log "pull: $_" }
python daily_update.py jkm 2>&1 | ForEach-Object { Log "$_" }
git checkout -- app_data/daily_update_status.json 2>$null     # that file belongs to the GitHub run
git add app_data/jkm_relief_centres.csv
git diff --cached --quiet
if ($LASTEXITCODE -ne 0) {
    git commit -q -m "JKM relief centre check $(Get-Date -Format 'yyyy-MM-dd HH:mm')" 2>&1 | ForEach-Object { Log "commit: $_" }
    git push -q 2>&1 | ForEach-Object { Log "push: $_" }
    if ($LASTEXITCODE -ne 0) {               # someone (the GitHub Action) pushed first: rebase and retry once
        git pull --rebase --autostash -q 2>&1 | ForEach-Object { Log "pull: $_" }
        git push -q 2>&1 | ForEach-Object { Log "push retry: $_" }
    }
    Log "pushed"
} else {
    Log "no change"
}
