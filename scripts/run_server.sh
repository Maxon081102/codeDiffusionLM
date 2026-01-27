#!/bin/bash
#
#   ./scripts/run_server.sh              # Default: 4-bit quantization
#   ./scripts/run_server.sh --8bit       # 8-bit quantization
#   ./scripts/run_server.sh --full       # Full precision (requires 24GB+ VRAM)
#

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}╔═══════════════════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║         LLaDA Code Completion API Server                  ║${NC}"
echo -e "${GREEN}╚═══════════════════════════════════════════════════════════╝${NC}"

# Default settings
export LLADA_MODEL_NAME="${LLADA_MODEL_NAME:-inclusionAI/LLaDA-MoE-7B-A1B-Base}"
export LLADA_DEVICE="${LLADA_DEVICE:-cuda}"
export LLADA_HOST="${LLADA_HOST:-0.0.0.0}"
export LLADA_PORT="${LLADA_PORT:-8000}"
export LLADA_MAX_CONCURRENT="${LLADA_MAX_CONCURRENT:-5}"

# Parse arguments
LLADA_4BIT="true"
LLADA_8BIT="false"

while [[ $# -gt 0 ]]; do
    case $1 in
        --8bit)
            LLADA_4BIT="false"
            LLADA_8BIT="true"
            shift
            ;;
        --full)
            LLADA_4BIT="false"
            LLADA_8BIT="false"
            shift
            ;;
        --port)
            export LLADA_PORT="$2"
            shift 2
            ;;
        --cpu)
            export LLADA_DEVICE="cpu"
            LLADA_4BIT="false"
            LLADA_8BIT="false"
            shift
            ;;
        --help|-h)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --8bit     Use 8-bit quantization (requires ~8GB VRAM)"
            echo "  --full     Use full precision (requires ~24GB VRAM)"
            echo "  --port N   Set server port (default: 8000)"
            echo "  --cpu      Run on CPU (slow, for testing only)"
            echo "  --help     Show this help message"
            echo ""
            echo "Default: 4-bit quantization (requires ~4GB VRAM)"
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            exit 1
            ;;
    esac
done

export LLADA_4BIT
export LLADA_8BIT

# Print configuration
echo ""
echo -e "${YELLOW}Configuration:${NC}"
echo "  Model:       $LLADA_MODEL_NAME"
echo "  Device:      $LLADA_DEVICE"
echo "  Quantization: $([ "$LLADA_4BIT" = "true" ] && echo "4-bit" || ([ "$LLADA_8BIT" = "true" ] && echo "8-bit" || echo "Full precision"))"
echo "  Host:        $LLADA_HOST"
echo "  Port:        $LLADA_PORT"
echo "  Max Concurrent: $LLADA_MAX_CONCURRENT"
echo ""

# Check for CUDA availability
if [ "$LLADA_DEVICE" = "cuda" ]; then
    if ! python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
        echo -e "${RED}Error: CUDA is not available but LLADA_DEVICE=cuda${NC}"
        echo "Please install CUDA or use --cpu flag"
        exit 1
    fi
    echo -e "${GREEN}✓ CUDA is available${NC}"
    python -c "import torch; print(f'  GPU: {torch.cuda.get_device_name(0)}')"
    python -c "import torch; print(f'  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')"
fi

echo ""
echo -e "${GREEN}Starting server...${NC}"
echo "API will be available at: http://${LLADA_HOST}:${LLADA_PORT}"
echo "API docs available at: http://${LLADA_HOST}:${LLADA_PORT}/docs"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

# Change to project root
cd "$(dirname "$0")/.."

# Run the server
python -m src.server
