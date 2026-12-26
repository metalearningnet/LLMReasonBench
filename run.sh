#!/bin/bash
set -euo pipefail

OS=$(uname -s)

readonly OUTPUT_DIR="./output"
readonly CHECKPOINT_DIR="$OUTPUT_DIR/checkpoint"
readonly EVAL_OUTPUT_DIR="$OUTPUT_DIR/eval"
CONFIG_FILE="conf/settings.yaml"
readonly TARGETS_DIR="./targets"
readonly VENV_DIR="./.venv"
readonly CONF_DIR="./conf"
readonly DATA_DIR="./data"
readonly LOG_DIR="./wandb"
readonly SRC_DIR="./src"
readonly SCRIPTS_DIR="./scripts"

if [[ -t 1 ]]; then
    readonly RED=$(tput setaf 1)
    readonly GREEN=$(tput setaf 2)
    readonly YELLOW=$(tput setaf 3)
    readonly BLUE=$(tput setaf 4)
    readonly BOLD=$(tput bold)
    readonly NC=$(tput sgr0)
else
    readonly RED='' GREEN='' YELLOW='' BLUE='' BOLD='' NC=''
fi

log() {
    local level="$1" color="$2" msg="$3" timestamp
    timestamp=$(date '+%Y-%m-%d %H:%M:%S')
    echo -e "${color}${BOLD}[${level}]${NC} ${timestamp} $msg" >&2
}

log_info()    { log "INFO"    "$BLUE"   "$1"; }
log_success() { log "SUCCESS" "$GREEN"  "$1"; }
log_warning() { log "WARNING" "$YELLOW" "$1"; }
log_error()   { log "ERROR"   "$RED"    "$1"; exit 1; }

check_os_support() {
    case "$OS" in
        Linux|Darwin)
            return 0
            ;;
        *)
            log_error "Unsupported operating system: $OS. This script only supports Linux and macOS."
            ;;
    esac
}

add_common_uv_paths() {
    case "$OS" in
        Linux)
            if [[ -d "$HOME/.local/bin" && ":$PATH:" != *":$HOME/.local/bin:"* ]]; then
                export PATH="$HOME/.local/bin:$PATH"
            fi
            ;;
        Darwin)
            if [[ -d "$HOME/.local/bin" && ":$PATH:" != *":$HOME/.local/bin:"* ]]; then
                export PATH="$HOME/.local/bin:$PATH"
            fi
            for p in "$HOME/Library/Python/3."*"/bin"; do
                if [[ -d "$p" && ":$PATH:" != *":$p:"* ]]; then
                    export PATH="$p:$PATH"
                fi
            done
            ;;
    esac
}

ensure_uv_installed() {
    add_common_uv_paths

    if command -v uv &>/dev/null; then
        return 0
    fi

    log_info "uv not found. Installing uv automatically..."

    if ! command -v "$PYTHON" &>/dev/null; then
        log_error "$PYTHON not found, cannot install uv via pip."
    fi

    "$PYTHON" -m pip --version &>/dev/null || log_error "pip not available for $PYTHON"

    "$PYTHON" -m pip install --user uv || log_error "pip install uv failed"

    add_common_uv_paths

    if ! command -v uv &>/dev/null; then
        log_error "uv installed via pip but 'uv' command not found in PATH. Tried adding common directories. Please add the appropriate Python script directory to your PATH manually."
    fi
    log_info "uv installed successfully: $(uv --version)"
}

show_help() {
cat <<EOF
Usage: $0 [COMMAND] [OPTIONS]

Commands:
  --generate              Run dataset generation
  --train                 Run model training
  --eval                  Run evaluation
  --compare               Compare models (accuracy + Wilson CI + McNemar)
  --clean                 Remove generated outputs and caches (keeps .venv)
  --clean-all             Remove everything, including the virtual environment
  -h, --help              Show this help message

Supported Datasets:
  gsm8k            GSM8K
  aime24           AIME24
  aime25           AIME25
  aime23           AIME23
  aqua             AQUA-RAT
  mmlupro          MMLU-Pro
  truthfulqa       TruthfulQA
  strategyqa       StrategyQA
  metamathqa       MetaMathQA
  amc23            AMC23
  math500          MATH500
  commonsenseqa    CommonsenseQA
  alfworld         ALFWorld (multi‑turn interactive)
  arc3             ARC-AGI-3 (multi‑turn interactive)

Generator Options:
  --dataset DATASET       Dataset to generate (see Supported Datasets)
  --mode MODE             Generation mode: train | test
  --api-key KEY           LLM API key
  --api-base URL          LLM API endpoint
  --provider NAME         API provider (e.g. deepseek, openai). Auto-loads matching *_API_KEY env var
  --model MODEL           Model name
  --num-examples NUM      Number of examples to generate
  --dry-run               Validate configuration without API calls

Training Options:
  --dataset DATASET       Dataset for training
  --model MODEL           Base model or checkpoint path
  --num-train NUM         Number of training examples
  --mode MODE             Training mode: supervised | fixed_length | multiturn
  --rl MODE               RL training mode: dpo | cpo | kto | orpo (requires --train)

Evaluation Options:
  --dataset DATASET       Dataset for evaluation
  --model MODEL           Trained model checkpoint
  --num-test NUM          Number of test examples
  --interactive           (Multi‑turn only) Use interactive environment evaluation

Examples:
  # Single‑turn CoT generation and training
  $0 --generate --dataset truthfulqa --mode train
  $0 --train --dataset truthfulqa --model Qwen/Qwen3.5-9B
  $0 --train --rl dpo --dataset truthfulqa --model Qwen/Qwen3.5-9B
  $0 --eval --dataset truthfulqa --model $CHECKPOINT_DIR

  # Multi‑turn interactive dataset (ALFWorld)
  $0 --generate --dataset alfworld
  $0 --train --dataset alfworld --model Qwen/Qwen3.5-9B --mode multiturn
  $0 --eval --dataset alfworld --model $CHECKPOINT_DIR
  $0 --eval --dataset alfworld --model $CHECKPOINT_DIR --interactive

EOF
}

parse_args() {
    local args=()
    
    while (( $# > 0 )); do
        case "$1" in
            --config)
                CONFIG_FILE="$2"
                args+=("$1" "$2")
                shift 2
                ;;
            -h|--help)
                show_help
                exit 0
                ;;
            *)
                args+=("$1")
                if [[ $# -gt 1 && ! "$2" =~ ^-- ]]; then
                    args+=("$2")
                    shift
                fi
                shift
                ;;
        esac
    done
    
    printf '%s\n' "${args[@]}"
}

check_config_file() {
    if [[ ! -f "${CONFIG_FILE:-}" ]]; then
        log_warning "Config file not found: $CONFIG_FILE"
        log_warning "Using command-line arguments only"
        return 1
    fi
    return 0
}

setup_directories() {
    local dirs=(
        "$CHECKPOINT_DIR"
        "$DATA_DIR"
    )
    
    for dir in "${dirs[@]}"; do
        if mkdir -p "$dir" 2>/dev/null; then
            log_info "Created directory: $dir"
        fi
    done
}

check_dependencies() {
    log_info "Dependencies will be resolved automatically by uv at runtime"
    return 0
}

validate_required_args() {
    local -n args_ref=$1
    local command=$2
    local missing=()
    
    case "$command" in
        --generate)
            [[ ! " ${args_ref[*]} " =~ "--dataset" ]] && missing+=("--dataset")
            [[ ! " ${args_ref[*]} " =~ "--mode" ]] && missing+=("--mode")
            ;;
        --train)
            [[ ! " ${args_ref[*]} " =~ "--model" ]] && missing+=("--model")
            ;;
        --eval)
            [[ ! " ${args_ref[*]} " =~ "--model" ]] && missing+=("--model")
            ;;
        --compare)
            [[ ! " ${args_ref[*]} " =~ "--manifest" ]] && missing+=("--manifest")
            ;;
    esac
    
    if (( ${#missing[@]} > 0 )); then
        log_warning "$command missing recommended arguments: ${missing[*]}"
        log_info "Will attempt to use defaults from config if available"
        return 1
    fi
    
    if [[ " ${args_ref[*]} " =~ "--rl" ]]; then
        local rl_mode=""
        for ((i=0; i<${#args_ref[@]}; i++)); do
            if [[ "${args_ref[i]}" == "--rl" && $((i+1)) -lt ${#args_ref[@]} ]]; then
                rl_mode="${args_ref[i+1]}"
                break
            fi
        done
        if [[ -n "$rl_mode" && "$rl_mode" != "dpo" && "$rl_mode" != "cpo" && "$rl_mode" != "kto" && "$rl_mode" != "orpo" ]]; then
            log_error "--rl mode must be 'dpo', 'cpo', 'kto', or 'orpo', got: $rl_mode"
            return 1
        fi
    fi
    
    return 0
}

run_command() {
    local command=$1
    shift
    local args=("$@")
    local python_script
    local operation
    
    case "$command" in
        --generate)
            python_script="$SRC_DIR/generator.py"
            operation="Dataset Generation"
            ;;
        --train)
            python_script="$SRC_DIR/train.py"
            operation="Training"
            ;;
        --eval)
            python_script="$SRC_DIR/eval.py"
            operation="Evaluation"
            ;;
        --compare)
            python_script="$SCRIPTS_DIR/compare_eval.py"
            operation="Model Comparison"
            ;;
        *)
            log_error "Unknown command: $command"
            return 1
            ;;
    esac
    
    if [[ ! -f "$python_script" ]]; then
        log_error "Python script not found: $python_script"
        return 1
    fi
    
    ensure_uv_installed
    
    log_info "Starting $operation"
    log_info "Running: uv run python $python_script ${args[*]}"
    
    if uv run python "$python_script" "${args[@]}"; then
        log_info "$operation completed!"
        return 0
    else
        log_error "$operation failed with exit code: $?"
        return 1
    fi
}

show_summary() {
    local command=$1
    shift
    local args=("$@")
    
    case "$command" in
        --train)
            log_info "Model checkpoint saved to: $CHECKPOINT_DIR/"
            local latest_checkpoint
            latest_checkpoint=$(find "$CHECKPOINT_DIR" -maxdepth 1 -type d -name "checkpoint-*" -printf "%T@ %p\n" 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)
            [[ -n "$latest_checkpoint" ]] && log_info "Latest checkpoint: $(basename "$latest_checkpoint")"
            
            if [[ " ${args[*]} " =~ "--rl" ]]; then
                local rl_mode=""
                for ((i=0; i<${#args[@]}; i++)); do
                    if [[ "${args[i]}" == "--rl" && $((i+1)) -lt ${#args[@]} ]]; then
                        rl_mode="${args[i+1]}"
                        break
                    fi
                done
                [[ -n "$rl_mode" ]] && log_info "RL training mode: $rl_mode"
            fi
            ;;
        --eval)
            local dataset=""
            for ((i=0; i<${#args[@]}; i++)); do
                if [[ "${args[i]}" == "--dataset" && $((i+1)) -lt ${#args[@]} ]]; then
                    dataset="${args[i+1]}"
                    break
                fi
            done
            
            if [[ -n "$dataset" ]]; then
                local result_dir="$EVAL_OUTPUT_DIR/$dataset"
                if [[ -d "$result_dir" ]]; then
                    local latest_result
                    latest_result=$(find "$result_dir" -name "*.json" -printf "%T@ %p\n" 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)
                    
                    if [[ -f "$latest_result" ]]; then
                        local accuracy
                        accuracy=$(grep -o '"accuracy":[[:space:]]*[0-9.]*' "$latest_result" | head -1 | cut -d: -f2 | tr -d ' ')
                        if [[ -n "$accuracy" ]]; then
                            local percentage
                            percentage=$(awk -v acc="$accuracy" 'BEGIN {printf "%.2f%%", acc * 100}')
                            log_info "Latest accuracy: $percentage"
                        fi
                    fi
                fi
            fi
            ;;
    esac
}

clean() {
    log_info "Cleaning generated outputs and caches (keeping the virtual environment)..."

    local dirs_to_clean=(
        "$OUTPUT_DIR" "$DATA_DIR" "$LOG_DIR" "$TARGETS_DIR"
        ".pytest_cache" ".ruff_cache" ".mypy_cache" ".uv-cache"
        "htmlcov" "offload"
    )
    for dir in "${dirs_to_clean[@]}"; do
        [[ -e "$dir" ]] && rm -rf "$dir"
    done

    find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
    find . -type f \( -name "*.py[co]" -o -name ".coverage" -o -name ".coverage.*" -o -name "coverage.xml" \) -delete 2>/dev/null || true

    log_success "Clean completed (virtual environment kept)."
}

clean_all() {
    clean
    if [[ -e "$VENV_DIR" ]]; then
        log_info "Removing virtual environment: $VENV_DIR"
        rm -rf "$VENV_DIR"
    fi
    log_success "Full clean completed (virtual environment removed)."
}

main() {
    check_os_support

    if (( $# == 0 )); then
        show_help
        exit 1
    fi
    
    local command="$1"
    shift
    
    case "$command" in
        -h|--help)
            show_help
            exit 0
            ;;
        --clean)
            clean
            exit 0
            ;;
        --clean-all)
            clean_all
            exit 0
            ;;
        --generate|--train|--eval|--compare)
            ensure_uv_installed
            ;;
        --rl)
            log_error "--rl is not a standalone command. Use: $0 --train --rl <dpo|cpo|kto|orpo> [other options]"
            show_help
            exit 1
            ;;
        *)
            log_error "Unknown command: $command"
            show_help
            exit 1
            ;;
    esac
    
    setup_directories
    check_config_file
    check_dependencies
    
    local args_array
    mapfile -t args_array < <(parse_args "$@")
    
    if ! validate_required_args args_array "$command"; then
        log_warning "Continuing with missing required arguments (defaults will be used if available)..."
    fi
    
    if run_command "$command" "${args_array[@]}"; then
        show_summary "$command" "${args_array[@]}"
    else
        log_error "Command failed"
        exit 1
    fi
}

main "$@"
