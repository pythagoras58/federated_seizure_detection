# Downloads CHB-MIT Scalp EEG Database v1.0.0 (open access, ODC-BY) with parallel connections.
# Resumable: files whose SHA-256 already matches are skipped; partial files are continued (-C -).
# Re-run until it reports "0 files to fetch".
param(
    [string]$Dest = "F:\tfei_data\chbmit-1.0.0\chb-mit-scalp-eeg-database-1.0.0",
    [int]$Parallel = 4
)
$ErrorActionPreference = "Stop"
# PhysioNet's open-data mirror on AWS S3 (physionet.org/files/... redirects here; the redirect path stalled under load)
$base = "https://physionet-open.s3.amazonaws.com/chbmit/1.0.0"
New-Item -ItemType Directory -Force $Dest | Out-Null

foreach ($f in @("RECORDS", "RECORDS-WITH-SEIZURES", "SUBJECT-INFO", "SHA256SUMS.txt", "LICENSE.txt")) {
    if (-not (Test-Path (Join-Path $Dest $f))) { curl.exe -sS -L --retry 5 -o (Join-Path $Dest $f) "$base/$f" }
}

# SHA256SUMS.txt lists every file in the release (EDFs, .seizures, summaries).
$sums = @{}
foreach ($line in Get-Content (Join-Path $Dest "SHA256SUMS.txt")) {
    if ($line.Trim()) { $h, $rel = $line -split "\s+", 2; $sums[$rel.Trim()] = $h }
}

$todo = @()
foreach ($rel in $sums.Keys) {
    if ($rel -notmatch "^chb\d\d/") { continue }
    $out = Join-Path $Dest ($rel -replace "/", "\")
    if ((Test-Path $out) -and ((Get-FileHash $out -Algorithm SHA256).Hash.ToLower() -eq $sums[$rel])) { continue }
    New-Item -ItemType Directory -Force (Split-Path $out) | Out-Null
    $todo += $rel
}
$log = Join-Path $Dest "download.log"
"$(Get-Date -Format s) START $($todo.Count) files to fetch, parallel=$Parallel" | Add-Content $log
if ($todo.Count -eq 0) { exit 0 }

# curl config file: one url/output pair per file
$cfg = Join-Path $Dest "curl_batch.cfg"
$todo | Sort-Object | ForEach-Object {
    "url = `"$base/$_`""
    # forward slashes: curl config treats backslashes in quoted strings as escapes (\t -> TAB)
    "output = `"$(($Dest -replace '\\', '/'))/$_`""
} | Set-Content -Encoding ascii $cfg

curl.exe -sS -L --retry 5 --retry-delay 10 -C - --parallel --parallel-max $Parallel -K $cfg
"$(Get-Date -Format s) END curl exit $LASTEXITCODE (re-run to verify and fetch anything missing)" | Add-Content $log
