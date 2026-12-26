#!/usr/bin/env bash
# Keep the optional harness and its Node runtime out of the global npm prefix.
set -eu
[[ ${INSTALL_DSH:-1} != 0 ]] || exit 0
command -v "${DSH_BIN:-dsh}" >/dev/null && exit 0
dir="$PWD/.venv/dsh"
[[ ! -x $dir/dsh ]] || exit 0
command -v npm >/dev/null || { echo 'Skipping dsh. Install npm and repeat make install.' >&2; exit 0; }
mkdir -p "$dir/app"
cd "$dir"
npm install --prefix "$dir" --no-audit --no-fund --no-package-lock node@24.24.0 npm@11
export PATH="$dir/node_modules/.bin:$PATH"
npm install --prefix "$dir/app" --no-audit --no-fund @deepseek-ai/dsh@0.3.0-rc.5
"$dir/app/node_modules/.bin/dsh" headless --help >/dev/null
cat >dsh <<'EOF'
#!/usr/bin/env bash
bin="$(dirname "$0")/node_modules/.bin"
export PATH="$bin:$PATH"
exec "$(dirname "$0")/app/node_modules/.bin/dsh" "$@"
EOF
chmod +x dsh
