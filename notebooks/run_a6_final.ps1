# A6: lockbox and E-CV (10 x 5) for the given candidates (comma-separated); predictions -> outputs/preds_a6.
# Retries a call when Windows refuses to start the process (access denied under load); finished files are skipped.
param([string]$Names)
Set-Location (Join-Path $PSScriptRoot '..')
foreach ($n in ($Names -split ',')) {
  foreach ($s in @('lockbox', 'ecv')) {
    for ($i = 0; $i -lt 6; $i++) {
      if ((Test-Path "outputs\preds_a6\${s}_${n}_PD_DD.csv") -and (Test-Path "outputs\preds_a6\${s}_${n}_PD_HC.csv")) { break }
      py notebooks\pd_final.py --out=preds_a6 $s $n
      Start-Sleep 5
    }
  }
}
