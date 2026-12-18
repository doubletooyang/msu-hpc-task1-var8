#!/bin/bash
# submit_cuda.sh -- постановка заданий Этапа 4 (MPI+CUDA + полноузловые CPU-эталоны) на IBM Polus.
#
# Режимы запуска:
#   bash submit_cuda.sh probe       # 1-узловой тест: nvidia-smi + 1/2 GPU (80x80) + 12000x18000 (5 шагов) + hybrid 20x8
#   bash submit_cuda.sh check       # проверка точности на 80x80 (seq, omp, mpi, hybrid, 1/2/4 GPU; f=0 и f=1)
#   bash submit_cuda.sh verify      # локальная сверка решений sols_cuda/* с эталоном seq_80x80
#   bash submit_cuda.sh bench_std   # стандартные сетки 400x600 и 800x1200 (полная сходимость delta=1e-6)
#   bash submit_cuda.sh bench_large # крупные сетки 4000x6000 (-maxit 100) и 12000x18000 (~13.8 ГБ, -maxit 40):
#                                   #   seq, omp(20,160), mpi(20,40), hybrid(20x8=160), mpi_cuda(1,2,4 GPU)
#   bash submit_cuda.sh bench6      # доп. замеры на 6 GPU (3 узла x 2 GPU)
#
# Переменные:
#   QUEUE=short (по умолч. short, PRIO 35, лимит 30 мин; для >30 мин задайте normal)
#   GPU_OPT=excl (num=G:mode=exclusive_process) | shared | simple | none
#   EXCL=1      (монопольный захват узла -x)
#   ROUNDS=3    (число повторов для f=0)

QUEUE=${QUEUE:-short}
GPU_OPT=${GPU_OPT:-excl}
EXCL=${EXCL:-1}
ROUNDS=${ROUNDS:-3}

mkdir -p logs_cuda sols_cuda
LAST=""

submit_job() {
    local name=$1 nprocs=$2 ptile=$3 cores_per_proc=$4 gpus_per_node=$5 wall=$6 body=$7
    local qline="" gline="" xline="" dep=""
    if [ "$QUEUE" != "none" ] && [ -n "$QUEUE" ]; then
        qline="#BSUB -q $QUEUE
"
    fi
    if [ "$EXCL" = "1" ]; then
        xline="#BSUB -x
"
    fi
    if [ "$gpus_per_node" -gt 0 ]; then
        case "$GPU_OPT" in
            excl)   gline="#BSUB -gpu \"num=${gpus_per_node}:mode=exclusive_process\"
" ;;
            shared) gline="#BSUB -gpu \"num=${gpus_per_node}:mode=shared:mps=yes\"
" ;;
            simple) gline="#BSUB -gpu \"num=${gpus_per_node}\"
" ;;
            none)   gline="" ;;
            *)      gline="#BSUB -gpu \"num=${gpus_per_node}:${GPU_OPT}\"
" ;;
        esac
    fi
    if [ -n "$LAST" ]; then
        dep="#BSUB -w \"ended($LAST)\"
"
    fi

    local jcf="#BSUB -J $name
#BSUB -n $nprocs
#BSUB -R \"span[ptile=$ptile]\"
#BSUB -R \"affinity[core($cores_per_proc)]\"
#BSUB -W $wall
#BSUB -o logs_cuda/$name.out
#BSUB -e logs_cuda/$name.err
${qline}${xline}${gline}${dep}source /polusfs/setenv/setup.SMPI
export DIAG=1
${body}"

    if [ -n "$DRY" ]; then
        echo "===== $name ====="; echo "$jcf"; LAST="DRY_$name"
    else
        local out id
        out=$(echo "$jcf" | bsub 2>&1)
        id=$(echo "$out" | sed -n 's/^Job <\([0-9]*\)>.*/\1/p')
        if [ -z "$id" ]; then echo "!!! $name : bsub error: $out"; return 1; fi
        echo ">>> $name : job $id${LAST:+ (after $LAST)}"
        LAST=$id
    fi
}

run_gpu() {
    local name=$1 g=$2 wall=$3; shift 3
    local ptile=$g gpn=$g
    if [ "$g" -gt 2 ]; then ptile=2; gpn=2; fi
    submit_job "$name" "$g" "$ptile" 1 "$gpn" "$wall" "mpiexec ./mpi_cuda $*"
}

run_seq() {
    local name=$1 wall=$2; shift 2
    submit_job "$name" 1 1 1 0 "$wall" "mpiexec ./seq $*"
}

run_omp() {
    local name=$1 t=$2 wall=$3; shift 3
    local cores=$t
    if [ "$cores" -gt 20 ]; then cores=20; fi
    submit_job "$name" 1 1 "$cores" 0 "$wall" "export OMP_NUM_THREADS=$t
export OMP_PROC_BIND=close
/polusfs/lsf/openmp/launchOpenMP.py ./omp $*"
}

run_mpi() {
    local name=$1 p=$2 wall=$3; shift 3
    local ptile=$p
    if [ "$ptile" -gt 20 ]; then ptile=20; fi
    submit_job "$name" "$p" "$ptile" 1 0 "$wall" "mpiexec ./mpi $*"
}

run_hyb20x8() {
    # 1 полный узел IBM Power8: 20 MPI-процессов x 8 SMT-нитей = 160 аппаратных потоков
    local name=$1 wall=$2; shift 2
    submit_job "$name" 20 20 1 0 "$wall" "export OMP_NUM_THREADS=8
export OMP_PLACES=threads
export OMP_PROC_BIND=close
mpiexec --map-by core --bind-to core ./hybrid $*"
}

case "$1" in
probe)
    submit_job probe_gpu 2 2 1 2 00:08 "echo '=== HOST ==='; hostname
echo '=== NVIDIA-SMI ==='; nvidia-smi
echo '=== TEST 1 GPU 80x80 ==='; mpiexec -n 1 ./mpi_cuda 80 80 -f 0
echo '=== TEST 2 GPU 80x80 ==='; mpiexec -n 2 ./mpi_cuda 80 80 -f 0
echo '=== TEST 1 GPU 12000x18000 maxit=5 ==='; mpiexec -n 1 ./mpi_cuda 12000 18000 -f 0 -maxit 5"
    run_hyb20x8 probe_hyb20x8 00:05 80 80 -f 0
    ;;

check)
    for fv in 0 1; do
        run_seq   chk_seq_80x80_f${fv}        00:05 80 80 -f $fv -o sols_cuda/seq_80x80_f${fv}.txt
        run_omp   chk_omp20_80x80_f${fv} 20   00:05 80 80 -f $fv -o sols_cuda/omp80_t20_f${fv}.txt
        run_mpi   chk_mpi20_80x80_f${fv} 20   00:05 80 80 -f $fv -o sols_cuda/mpi80_p20_f${fv}.txt
        run_hyb20x8 chk_hyb20x8_80x80_f${fv}  00:05 80 80 -f $fv -o sols_cuda/hyb80_20x8_f${fv}.txt
        for g in 1 2 4; do
            run_gpu chk_cuda_80x80_g${g}_f${fv} $g 00:05 80 80 -f $fv -o sols_cuda/cuda80_g${g}_f${fv}.txt
        done
    done
    ;;

verify)
    echo "=== Summary of check logs ==="
    for f in logs_cuda/chk_*.out; do
        [ -f "$f" ] || continue
        echo "--- $f ---"
        grep -E '^(version=|gpu_device=|iterations=|time_setup=|breakdown |diag )' "$f" || true
    done
    echo "=== Max |w - w_seq| on 80x80 ==="
    for fv in 0 1; do
        ref="sols_cuda/seq_80x80_f${fv}.txt"
        [ -s "$ref" ] || { echo "missing $ref"; continue; }
        for sol in sols_cuda/omp80_t20_f${fv}.txt sols_cuda/mpi80_p20_f${fv}.txt sols_cuda/hyb80_20x8_f${fv}.txt sols_cuda/cuda80_g1_f${fv}.txt sols_cuda/cuda80_g2_f${fv}.txt sols_cuda/cuda80_g4_f${fv}.txt; do
            [ -s "$sol" ] || { echo "missing $sol"; continue; }
            awk '
                /^#/ { next }
                NR==FNR { a[FNR]=$3; next }
                { d=$3-a[FNR]; if (d<0) d=-d; if (d>m) m=d; n++ }
                END { printf "%-34s : points=%d max_abs_diff=%.3e\n", fn, n, m }
            ' fn="$sol" "$ref" "$sol"
        done
    done
    ;;

bench_std)
    # Стандартные сетки 400x600 и 800x1200 (полная сходимость delta=1e-6)
    for r in $(seq 1 $ROUNDS); do
        run_seq     std_seq_400x600_f0       00:08 400 600  -f 0
        run_seq     std_seq_800x1200_f0      00:10 800 1200 -f 0
        run_omp     std_omp20_400x600_f0  20 00:08 400 600  -f 0
        run_omp     std_omp20_800x1200_f0 20 00:08 800 1200 -f 0
        run_mpi     std_mpi20_400x600_f0  20 00:08 400 600  -f 0
        run_mpi     std_mpi20_800x1200_f0 20 00:08 800 1200 -f 0
        run_hyb20x8 std_hyb20x8_400x600_f0   00:08 400 600  -f 0
        run_hyb20x8 std_hyb20x8_800x1200_f0  00:08 800 1200 -f 0
        for g in 1 2 4; do
            run_gpu std_cuda_400x600_g${g}_f0  $g 00:08 400 600  -f 0
            run_gpu std_cuda_800x1200_g${g}_f0 $g 00:08 800 1200 -f 0
        done
    done
    # 1 прогон f=1 на 400x600 и 800x1200 (1/2/4 GPU)
    for g in 1 2 4; do
        run_gpu std_cuda_400x600_g${g}_f1  $g 00:08 400 600  -f 1
        run_gpu std_cuda_800x1200_g${g}_f1 $g 00:08 800 1200 -f 1
    done
    ;;

bench_large)
    # Средне-крупная сетка 4000x6000 (~1.54 ГБ, -maxit 100) + почти полный GPU 12000x18000 (~13.84 ГБ, -maxit 40)
    # 4000x6000: 2 прогона (seq, omp20, mpi20, hyb20x8, cuda 1/2/4)
    for r in 1 2; do
        run_seq     lg4k_seq_f0        00:10 4000 6000 -f 0 -maxit 100
        run_omp     lg4k_omp20_f0   20 00:08 4000 6000 -f 0 -maxit 100
        run_mpi     lg4k_mpi20_f0   20 00:08 4000 6000 -f 0 -maxit 100
        run_hyb20x8 lg4k_hyb20x8_f0    00:08 4000 6000 -f 0 -maxit 100
        for g in 1 2 4; do
            run_gpu lg4k_cuda_g${g}_f0 $g 00:08 4000 6000 -f 0 -maxit 100
        done
    done

    # 12000x18000 (~13.84 ГБ, 86.5% HBM2 Tesla P100 16 ГБ, -maxit 40):
    # seq (1 ядро, ~3 мин) — 2 прогона; параллельные версии — 3 прогона
    for r in 1 2; do
        run_seq     lg12k_seq_f0       00:15 12000 18000 -f 0 -maxit 40
    done
    for r in $(seq 1 $ROUNDS); do
        run_omp     lg12k_omp20_f0   20  00:10 12000 18000 -f 0 -maxit 40
        run_omp     lg12k_omp160_f0  160 00:10 12000 18000 -f 0 -maxit 40
        run_mpi     lg12k_mpi20_f0   20  00:10 12000 18000 -f 0 -maxit 40
        run_mpi     lg12k_mpi40_f0   40  00:10 12000 18000 -f 0 -maxit 40
        run_hyb20x8 lg12k_hyb20x8_f0     00:10 12000 18000 -f 0 -maxit 40
        for g in 1 2 4; do
            run_gpu lg12k_cuda_g${g}_f0 $g 00:10 12000 18000 -f 0 -maxit 40
        done
    done
    ;;

bench6)
    for r in 1 2 3; do
        run_gpu std_cuda_400x600_g6_f0   6 00:08 400   600   -f 0
        run_gpu std_cuda_800x1200_g6_f0  6 00:08 800   1200  -f 0
        run_gpu lg4k_cuda_g6_f0          6 00:08 4000  6000  -f 0 -maxit 100
        run_gpu lg12k_cuda_g6_f0         6 00:10 12000 18000 -f 0 -maxit 40
    done
    ;;

weak)
    # Слабая масштабируемость: фиксированная нагрузка 12000x18000 (~12.89 GiB) на КАЖДУЮ GPU
    #   1 GPU: 12000x18000 (12.89 GiB), 2 GPU: 12000x36000 (25.78 GiB),
    #   4 GPU: 24000x36000 (51.55 GiB), 6 GPU: 24000x54000 (77.33 GiB, 1.296e9 узлов!)
    for r in 1 2; do
        run_gpu weak_cuda_g2_12kx36k 2 00:08 12000 36000 -f 0 -maxit 40
        run_gpu weak_cuda_g4_24kx36k 4 00:08 24000 36000 -f 0 -maxit 40
        run_gpu weak_cuda_g6_24kx54k 6 00:08 24000 54000 -f 0 -maxit 40
    done
    ;;

*)
    echo "Usage: bash submit_cuda.sh probe|check|verify|bench_std|bench_large|bench6|weak"
    exit 1
    ;;
esac
