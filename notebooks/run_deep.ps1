# Deep window-level comparators: lockbox + first 3 E-CV repeats (protocol A2).
Set-Location (Join-Path $PSScriptRoot '..')
$env:NT = '3'
foreach ($arch in 'cnn', 'attn') {
  foreach ($task in 'PD_DD', 'PD_HC') {
    if (-not (Test-Path "outputs\preds\lockbox_${arch}_${task}.csv")) { py notebooks\pd_deep.py $arch $task lockbox 1 lockbox 2>$null }
    if (-not (Test-Path "outputs\preds\ecv_${arch}_${task}.csv")) { py notebooks\pd_deep.py $arch $task ecv 3 ecv 2>$null }
  }
}
'deep_done'
