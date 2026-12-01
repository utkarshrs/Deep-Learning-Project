#!/bin/bash
# Submit the Atom-JEPA strategy comparison to LSF (V100 queue from finetune.sh, fp32, no compile).
#
#   bash run_strategies.sh                  # both tasks (10 jobs)
#   bash run_strategies.sh regression       # one task (5 jobs)
#   bash run_strategies.sh classification
#   bash run_strategies.sh compare          # print the results table after the jobs finish
#
# Run on the login node from the starter directory. One change per run versus the baseline:
#   base       1 conformer, full fine-tuning               (reference)
#   probe      1 conformer, encoder frozen, readout only
#   lpft       1 conformer, 5 readout-only epochs, then everything
#   conf5      5 conformers, full fine-tuning
#   lpft_conf5 5 conformers + LP-FT                         (both strategies together)
# Results: runs/<task>/atom_jepa_<run>/<timestamp>/
set -euo pipefail
cd "$(dirname "$0")"

if [[ "${1:-}" == compare ]]; then
    python3 - <<'EOF'
import json
from pathlib import Path
for task, metric, better in [('regression', 'macro_ST-RAE', 'lower'), ('classification', 'macro_MCC', 'higher')]:
    rows = []
    for d in sorted(Path('runs', task).glob('atom_jepa_*/*/')):
        if (d / 'test_metrics.json').exists():
            val = json.loads((d / 'validation_metrics.json').read_text())[metric]
            test = json.loads((d / 'test_metrics.json').read_text())[metric]
            rows.append((d.parent.name, d.name, val, test))
    if rows:
        print(f'\n{task}: {metric} ({better} is better)')
        print(f'{"run":<24}{"timestamp":<22}{"val":>9}{"test":>9}')
        for run, stamp, val, test in rows:
            fmt = lambda x: f'{x:9.4f}' if x is not None else f'{"n/a":>9}'
            print(f'{run:<24}{stamp:<22}{fmt(val)}{fmt(test)}')
EOF
    exit 0
fi

case "${1:-both}" in
    regression|classification) TASKS=("$1") ;;
    both) TASKS=(regression classification) ;;
    *) echo "Usage: bash $0 [regression|classification|both|compare]" >&2; exit 2 ;;
esac
mkdir -p outputs

# The 5-conformer runs need data/conformers_5. Its manifest gets a "molecules" count only when
# make_conformers.py finishes; otherwise submit that job and make the conf5 runs wait for it.
DEPEND=()
if ! grep -q '"molecules"' data/conformers_5/manifest.json 2>/dev/null; then
    CONF_JOB=$(bsub -env "K=5" < make_conformers.sh | sed -n 's/^Job <\([0-9]*\)>.*/\1/p')
    [[ -n "$CONF_JOB" ]] || { echo "Could not submit make_conformers.sh" >&2; exit 1; }
    echo "Submitted conformer job $CONF_JOB; 5-conformer runs wait for it"
    DEPEND=(-w "done($CONF_JOB)")
fi

submit() {  # task, run name, overrides, [dependency args]
    local task=$1 run=$2 overrides=$3; shift 3
    local short=${task:0:3}
    bsub -J "ajepa_${short}_${run}" "$@" \
        -env "MODEL=atom_jepa, TASK=$task, OVERRIDES=model.name=atom_jepa_$run $overrides" < finetune.sh
}

for task in "${TASKS[@]}"; do
    submit "$task" base       "model.num_conformers=1 model.freeze_encoder=false model.freeze_epochs=0"
    submit "$task" probe      "model.num_conformers=1 model.freeze_encoder=true model.freeze_epochs=0"
    submit "$task" lpft       "model.num_conformers=1 model.freeze_encoder=false model.freeze_epochs=5"
    submit "$task" conf5      "model.num_conformers=5 model.freeze_encoder=false model.freeze_epochs=0" ${DEPEND[@]+"${DEPEND[@]}"}
    submit "$task" lpft_conf5 "model.num_conformers=5 model.freeze_encoder=false model.freeze_epochs=5" ${DEPEND[@]+"${DEPEND[@]}"}
done
echo "Check progress with: bjobs -w    Compare when done: bash $0 compare"
