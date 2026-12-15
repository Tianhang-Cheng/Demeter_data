#!/usr/bin/env bash
#
# Demeter 批量重建的启动 / 清理包装。
#
#   scripts/reconstruction/run_batch.sh                      清掉旧 job,断点续跑(保留 recon/)
#   scripts/reconstruction/run_batch.sh --wipe               清掉旧 job + 删 recon/,从零重跑
#   scripts/reconstruction/run_batch.sh stop                 只清掉旧 job
#   scripts/reconstruction/run_batch.sh status               看现在在跑什么
#   scripts/reconstruction/run_batch.sh -- --videos IMG_7811 --gpus 0     冒烟:多余参数透传给 batch_demeter.py
#
# 为什么要这个脚本:batch_demeter.py 自己不防重复启动,两个进程跑同一个 recon/
# 会互相踩(一个在写 input/000251.png.tmp.png,另一个把它当成一帧去读),
# 表现就是 extract/color/sfm 秒级 failed。这里用 flock 让重复启动不可能发生。
#
set -euo pipefail

# 本脚本位于 scripts/reconstruction/，项目根目录在上两级
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$SCRIPT_DIR"

# ---- 可用环境变量覆盖 -------------------------------------------------------
PYTHON="${PYTHON:-/miniforge/envs/3.10.11/bin/python}"
BATCH_SCRIPT="${BATCH_SCRIPT:-scripts/reconstruction/batch_demeter.py}"   # 换驱动脚本 / 沙箱自测用
OUT_ROOT="${OUT_ROOT:-$SCRIPT_DIR/recon}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
JOBS_PER_GPU="${JOBS_PER_GPU:-2}"
SFM_WORKERS="${SFM_WORKERS:-10}"     # SFM_WORKERS * SFM_THREADS <= 核数(本机 88)
SFM_THREADS="${SFM_THREADS:-8}"
TARGET_FRAMES="${TARGET_FRAMES:-500}"
S3_DEST="${S3_DEST-s3://img-gen/experiments/tianhang/demeter_result}"   # S3_DEST= 可关掉上传
UPLOAD_WHAT="${UPLOAD_WHAT:-mesh}"

LOCK_FILE="$SCRIPT_DIR/.run.lock"
PID_FILE="$SCRIPT_DIR/.run.pid"
LOG_DIR="$SCRIPT_DIR/logs"
LOG_LINK="$SCRIPT_DIR/run.log"

# stage 脚本名。批量驱动会以 `python <script> ... <OUT_ROOT>/...` 的形式起它们,
# 所以认一个进程属于本 pipeline 的条件是:argv[0] 是 python、脚本名是某个 argv、
# 且某个 argv 落在 OUT_ROOT 下面。
STAGE_SCRIPTS=(
    sfm_pycolmap.py
    color_normalize.py
    filter_frames.py
    extract_frames.py
    train.py
    render.py
)

log() { printf '[run_batch] %s\n' "$*" >&2; }

# ---- 找进程 -----------------------------------------------------------------
# 不用 `pgrep -f <脚本名>`:那是拿子串去撞整条命令行,任何命令行里出现
# "batch_demeter.py" 的 shell(包括本脚本的调用者、一个 grep)都会被当成 job
# 杀掉。这里读 /proc/<pid>/cmdline 逐项比对,argv[0] 必须是 python 解释器,
# shell 因此天然被排除。
proc_argv() {
    local pid="$1"
    [[ -r "/proc/$pid/cmdline" ]] || return 1
    mapfile -d '' -t PROC_ARGV < "/proc/$pid/cmdline" 2>/dev/null || return 1
    ((${#PROC_ARGV[@]} >= 2)) || return 1
    [[ "${PROC_ARGV[0]##*/}" == python* ]] || return 1
    return 0
}

# 是否是本 pipeline 的进程。$2 为空表示只认批量驱动本身。
is_pipeline_proc() {
    local pid="$1" kind="$2" arg name script matched_script=0 matched_root=0
    proc_argv "$pid" || return 1

    for arg in "${PROC_ARGV[@]}"; do
        name="${arg##*/}"
        if [[ "$kind" == "batch" ]]; then
            [[ "$name" == "${BATCH_SCRIPT##*/}" ]] && return 0
        else
            for script in "${STAGE_SCRIPTS[@]}"; do
                [[ "$name" == "$script" ]] && matched_script=1
            done
            [[ "$arg" == "$OUT_ROOT"/* || "$arg" == "$OUT_ROOT" ]] && matched_root=1
        fi
    done
    ((matched_script && matched_root)) && return 0
    return 1
}

# 本进程的祖先链,永远不碰(双保险,正常情况它们是 shell,已被 argv[0] 排除)
is_ancestor() {
    local target="$1" pid="$$" ppid
    while [[ -n "$pid" && "$pid" != "0" && "$pid" != "1" ]]; do
        [[ "$pid" == "$target" ]] && return 0
        ppid="$(awk '{print $4}' "/proc/$pid/stat" 2>/dev/null || true)"
        [[ "$ppid" == "$pid" ]] && break
        pid="$ppid"
    done
    return 1
}

find_pipeline_pids() {
    local kind="$1" dir pid
    for dir in /proc/[0-9]*; do
        pid="${dir#/proc/}"
        is_ancestor "$pid" && continue
        is_pipeline_proc "$pid" "$kind" && printf '%s\n' "$pid"
    done
    return 0
}

# ---- 杀进程树 ---------------------------------------------------------------
# 递归收集后代:batch_demeter.py 下面挂着 stage 脚本,stage 脚本下面还有
# multiprocessing 的 worker(color 一个 job 就 8 个),光杀父进程会留一地孤儿。
collect_descendants() {
    local pid="$1" child
    for child in $(pgrep -P "$pid" 2>/dev/null || true); do
        collect_descendants "$child"
        printf '%s\n' "$child"
    done
    return 0
}

kill_tree() {
    local root="$1" pids=()
    kill -0 "$root" 2>/dev/null || return 0

    mapfile -t pids < <(collect_descendants "$root"; printf '%s\n' "$root")
    [[ ${#pids[@]} -eq 0 ]] && return 0

    kill -TERM "${pids[@]}" 2>/dev/null || true
    # SfM / 训练进程收到 TERM 后要几秒才退,给 10 s 再补 KILL
    local waited=0
    while ((waited < 10)); do
        local alive=0 p
        # 注意别写成 `kill -0 "$p" && alive=1 && break`:进程已经死光时
        # for 循环整体返回非 0,set -e 会把脚本静默掐掉(杀完旧 job 就不启动新的)
        for p in "${pids[@]}"; do
            if kill -0 "$p" 2>/dev/null; then
                alive=1
                break
            fi
        done
        ((alive)) || return 0
        sleep 1
        waited=$((waited + 1))
    done
    kill -KILL "${pids[@]}" 2>/dev/null || true
    return 0
}

# ---- 清理 -------------------------------------------------------------------
stop_jobs() {
    local found=0 pid

    # 1) 本脚本自己起的那个(有 pidfile)
    if [[ -f "$PID_FILE" ]]; then
        pid="$(cat "$PID_FILE" 2>/dev/null || true)"
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
            log "停掉 $BATCH_SCRIPT (pid $pid) 及其子进程"
            kill_tree "$pid"
            found=1
        fi
        rm -f "$PID_FILE"
    fi

    # 2) 手工 `python scripts/reconstruction/batch_demeter.py ...` 起的、或上次没收干净的
    for pid in $(find_pipeline_pids batch); do
        log "停掉遗留的 $BATCH_SCRIPT (pid $pid)"
        kill_tree "$pid"
        found=1
    done

    # 3) 父进程已经没了、还在跑的 stage 子进程
    for pid in $(find_pipeline_pids stage); do
        log "停掉孤儿 stage 进程 (pid $pid)"
        kill_tree "$pid"
        found=1
    done

    ((found)) || log "没有在跑的 job"

    # 4) color 阶段被打断会留下 <frame>.png.tmp.png;留着会让下次 color/sfm
    #    直接报 'failed to read frame',而阶段判据查不出来,所以必须清掉。
    if [[ -d "$OUT_ROOT" ]]; then
        local leftovers
        leftovers="$(find "$OUT_ROOT" -name '*.tmp.png' -print 2>/dev/null | wc -l)"
        if ((leftovers > 0)); then
            log "清掉 $leftovers 个 color 阶段的残留 .tmp.png"
            find "$OUT_ROOT" -name '*.tmp.png' -delete 2>/dev/null || true
        fi
    fi

    rm -f "$LOCK_FILE"
}

wipe_out_root() {
    [[ -d "$OUT_ROOT" ]] || { log "$OUT_ROOT 不存在,无需删除"; return 0; }

    local size
    size="$(du -sh "$OUT_ROOT" 2>/dev/null | cut -f1)"
    if [[ "${ASSUME_YES:-0}" != "1" && -t 0 ]]; then
        read -r -p "[run_batch] 删除 $OUT_ROOT ($size)?已上传 S3 的结果不受影响。[y/N] " reply
        [[ "$reply" == [yY] ]] || { log "取消"; exit 1; }
    fi
    log "删除 $OUT_ROOT ($size)"
    rm -rf "$OUT_ROOT"
}

# ---- 状态 -------------------------------------------------------------------
show_status() {
    local pids stage_pids
    mapfile -t pids < <(find_pipeline_pids batch)
    if [[ ${#pids[@]} -eq 0 ]]; then
        log "没有 $BATCH_SCRIPT 在跑"
    else
        ((${#pids[@]} > 1)) && log "警告:${#pids[@]} 个 $BATCH_SCRIPT 同时在跑,它们会互相踩,跑 'scripts/reconstruction/run_batch.sh' 收拾"
        ps -o pid,etime,args -p "${pids[@]}" | sed 's/^/  /'
        mapfile -t stage_pids < <(find_pipeline_pids stage)
        log "stage 进程:${#stage_pids[@]} 个"
    fi
    if [[ -e "$LOG_LINK" ]]; then
        log "$(readlink -f "$LOG_LINK") 最后几行:"
        tail -5 "$LOG_LINK" | sed 's/^/  /'
    fi
}

# ---- 启动 -------------------------------------------------------------------
start_job() {
    mkdir -p "$LOG_DIR"
    local stamp log_file
    stamp="$(date +%Y%m%d_%H%M%S)"
    log_file="$LOG_DIR/run_$stamp.log"
    ln -sfn "$log_file" "$LOG_LINK"

    local cmd=(
        "$PYTHON" "$BATCH_SCRIPT"
        --out_root "$OUT_ROOT"
        --gpus "$GPUS"
        --jobs_per_gpu "$JOBS_PER_GPU"
        --sfm_workers "$SFM_WORKERS"
        --sfm_threads "$SFM_THREADS"
        --target_frames "$TARGET_FRAMES"
        --upload_what "$UPLOAD_WHAT"
    )
    # S3_DEST 为空就自动去掉 upload 阶段,否则 argparse 会直接报错退出
    if [[ -n "$S3_DEST" ]]; then
        cmd+=(--s3_dest "$S3_DEST")
    else
        log "S3_DEST 为空,只跑到 mesh,不传 S3"
        cmd+=(--stages extract,filter,color,sfm,views,train,mesh)
    fi
    # 透传的参数放最后,argparse 后出现的同名选项覆盖前面的
    cmd+=("$@")

    # flock -n:锁被占就立刻退出(exit 1),而不是排队等。
    # flock 会 exec 掉命令,所以 $! 就是 batch_demeter 本身的 pid。
    nohup flock -n "$LOCK_FILE" "${cmd[@]}" >> "$log_file" 2>&1 &
    local pid=$!
    echo "$pid" > "$PID_FILE"

    sleep 3
    if ! kill -0 "$pid" 2>/dev/null; then
        rm -f "$PID_FILE"
        log "启动失败,日志:"
        tail -20 "$log_file" | sed 's/^/  /'
        exit 1
    fi

    log "已启动 (pid $pid)"
    log "日志:tail -f $LOG_LINK"
    log "某个阶段的细节:tail -f $OUT_ROOT/<date>/<video>/logs/<stage>.log"
    log "停掉:scripts/reconstruction/run_batch.sh stop"
}

# ---- 参数 -------------------------------------------------------------------
ACTION="restart"
WIPE=0
PASSTHRU=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        start|restart)  ACTION="restart"; shift ;;
        stop)           ACTION="stop"; shift ;;
        status)         ACTION="status"; shift ;;
        --wipe)         WIPE=1; shift ;;
        --yes|-y)       ASSUME_YES=1; shift ;;
        --)             shift; PASSTHRU+=("$@"); break ;;
        -h|--help)      awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' \
                            "${BASH_SOURCE[0]}"; exit 0 ;;
        *)              PASSTHRU+=("$1"); shift ;;   # 其余一律透传
    esac
done

case "$ACTION" in
    status) show_status ;;
    stop)   stop_jobs ;;
    restart)
        stop_jobs
        ((WIPE)) && wipe_out_root
        start_job "${PASSTHRU[@]+"${PASSTHRU[@]}"}"
        ;;
esac
