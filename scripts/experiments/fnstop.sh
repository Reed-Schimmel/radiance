#!/bin/sh
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
. "$ROOT/scripts/serve-common.sh"
rad_stop_server
