# Final evaluation queue (after FROZEN). Cheap methods first: lockbox, then E-CV (10 repeats); heavy comparators last.
$ErrorActionPreference = 'Continue'
Set-Location (Join-Path $PSScriptRoot '..')
$cheap = 'dss','dss_motion','nms_lr','bandpower_lr','bandpower_nms_lr','abl_noall','abl_noviews','abl_binary','abl_accgyr','abl_round1','dss_demo'
py notebooks\pd_final.py lockbox @cheap 2>$null
py notebooks\pd_final.py ecv @cheap 2>$null
'final_cheap_done'
