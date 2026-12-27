#!/usr/bin/env bash
# Install DeepSeek Harness and its own Node runtime under .venv/dsh (#15756). The machine
# needs no Node or npm (#15866). Run it after `uv sync`, which refuses a .venv that holds
# only this folder.
set -euo pipefail
[[ ${INSTALL_DSH:-1} != 0 ]] || exit 0
command -v "${DSH_BIN:-dsh}" >/dev/null && exit 0
dir="$PWD/.venv/dsh"
[[ ! -x $dir/dsh ]] || exit 0

# The checksums are those of https://nodejs.org/dist/v24.24.0/SHASUMS256.txt.
version=v24.24.0
case "$(uname -s)-$(uname -m)" in
  Linux-x86_64) platform=linux-x64 sum=dde10a3a9dc4b3a942ecd0aef322dd9ed3ad869eebe7988cfba8101efd6ea937 ;;
  Linux-aarch64) platform=linux-arm64 sum=b6f6681e3560e4d61ffbcd6686e25640624276f4b6b28015647bbeee0fb9a5a8 ;;
  Darwin-x86_64) platform=darwin-x64 sum=584e8ea7a28ae61bd74d550c23883026b6febf7c0def35588a0ff62128875272 ;;
  Darwin-arm64) platform=darwin-arm64 sum=a729e07b7a04780eaf657544ab0a6d6c25a64a06f835cbc4caf50d9fe4126e14 ;;
  *) echo "No Node $version download for $(uname -s) $(uname -m). Set DSH_BIN to your own dsh." >&2; exit 1 ;;
esac

sha256() {
  if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1
}

echo "Installing dsh and Node $version in .venv/dsh. The download can take a few minutes."
rm -rf "$dir"
mkdir -p "$dir/node" "$dir/app"
archive="$dir/node.tar.gz"
curl -fsSL --retry 3 -o "$archive" "https://nodejs.org/dist/$version/node-$version-$platform.tar.gz"
if [[ $(sha256 "$archive") != "$sum" ]]; then
  rm -f "$archive"
  echo "The Node download does not match its checksum. Nothing was installed." >&2
  exit 1
fi
tar -xzf "$archive" -C "$dir/node" --strip-components=1
rm -f "$archive"
export PATH="$dir/node/bin:$PATH"
npm install --prefix "$dir/app" --no-audit --no-fund @deepseek-ai/dsh@0.3.0-rc.5
"$dir/app/node_modules/.bin/dsh" headless --help >/dev/null
cat >"$dir/dsh" <<'EOF'
#!/usr/bin/env bash
here="$(dirname "$0")"
export PATH="$here/node/bin:$PATH"
exec "$here/app/node_modules/.bin/dsh" "$@"
EOF
chmod +x "$dir/dsh"
