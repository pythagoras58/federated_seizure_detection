# One-shot: download/verify CHB-MIT, then preprocess. Safe to stop and re-run at any time
# (finished files are skipped, partial downloads resume).
#   powershell -NoProfile -ExecutionPolicy Bypass -File "E:\Hui Second Paper\scripts\run_download_and_preprocess.ps1"
$ErrorActionPreference = "Stop"
$proj = "E:\Hui Second Paper"
$raw  = "F:\tfei_data\chbmit-1.0.0\chb-mit-scalp-eeg-database-1.0.0"
$out  = "F:\tfei_data\processed"
$py   = "F:\tfei_env\Scripts\python.exe"
$log  = Join-Path $raw "download.log"

if (Get-Process curl -ErrorAction SilentlyContinue) {
    Write-Host "Another download (curl) is running. Close it first, or wait for it to finish." -ForegroundColor Yellow
    exit 1
}

# 1) Download + SHA-256 verify, up to 5 passes until nothing is missing
for ($pass = 1; $pass -le 5; $pass++) {
    Write-Host "Download pass $pass ..."
    & powershell -NoProfile -ExecutionPolicy Bypass -File "$proj\scripts\download_chbmit.ps1" -Dest $raw -Parallel 6
    $last = (Select-String -Path $log -Pattern "START (\d+) files" | Select-Object -Last 1).Matches[0].Groups[1].Value
    Write-Host "  files still to fetch at start of this pass: $last"
    if ($last -eq "0") { break }
}
if ($last -ne "0") { Write-Host "Some files still missing after 5 passes; re-run this script later." -ForegroundColor Yellow }

# 2) Preprocess (only verified files are processed; re-running skips finished ones)
Write-Host "Preprocessing ..."
& $py "$proj\scripts\preprocess_chbmit.py" --raw $raw --out $out --workers 3
Write-Host "Done. Manifest: $out\manifest.csv"
