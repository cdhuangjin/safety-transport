param(
    [ValidateSet('smoke', 'main', 'ablation')]
    [string]$Stage = 'smoke'
)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $project

$config = Join-Path $project '03_配置/021_first_round.yaml'
if (-not (Test-Path $config)) { throw "配置不存在: $config" }
if (-not (Test-Path 'train.py')) { throw '尚未实现 train.py；当前脚本只提供执行顺序，不会启动不存在的训练程序。' }
if (-not (Test-Path 'evaluate.py')) { throw '尚未实现 evaluate.py；当前脚本只提供执行顺序，不会启动不存在的评估程序。' }

$seeds = @(5, 17, 29)
$methods = @('split_cp_aps', 'mondrian_cp', 'adaptive_cp_fixed_window', 'selective_temperature', 'shift_cp')
$ablations = @('minus_drift', 'random_drift_score', 'minus_entropy', 'minus_mmd', 'fixed_threshold', 'continue_update')

function Invoke-Eval($seed, $method, $ablation='none') {
    $run = "021-first-round-seed${seed}-${method}-${ablation}"
    python evaluate.py --config $config --seed $seed --method $method --ablation $ablation --run-name $run
}

switch ($Stage) {
    'smoke' {
        python train.py --config $config --seed 5 --smoke --run-name 021-smoke-seed5
        foreach ($method in $methods) { Invoke-Eval 5 $method }
    }
    'main' {
        foreach ($seed in $seeds) {
            python train.py --config $config --seed $seed --run-name "021-clean-classifier-seed${seed}"
            foreach ($method in $methods) { Invoke-Eval $seed $method }
        }
    }
    'ablation' {
        foreach ($seed in $seeds) {
            foreach ($ablation in $ablations) { Invoke-Eval $seed 'shift_cp' $ablation }
        }
    }
}

