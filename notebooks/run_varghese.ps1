# Varghese et al. replica on E-CV repeat 0 (protocol A4); waits for the lockbox run to finish first.
Set-Location (Join-Path $PSScriptRoot '..')
while (-not (Test-Path 'outputs\preds\lockbox_varghese_full_PD_HC.csv')) { Start-Sleep -Seconds 30 }
py notebooks\pd_final.py --reps=1 ecv varghese_full varghese_watch 2>$null
'varghese_done'
