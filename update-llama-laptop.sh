#!/bin/bash
set -e

HOST="github.com"
OWNER="lemonade-sdk"
REPO="llamacpp-rocm"
INSTALL_DIR="/home/pablo/Programas/llama-cpp"
VERSION_FILE="$INSTALL_DIR/.version"

echo "🔍 Comprobando última versión en GitHub..."

LATEST_URL=$(curl -Ls -o /dev/null -w %{url_effective} "https://${HOST}/${OWNER}/${REPO}/releases/latest")
LATEST_TAG=$(basename "$LATEST_URL")

if [ -z "$LATEST_TAG" ] || [ "$LATEST_TAG" = "latest" ]; then
    echo "❌ No se pudo detectar la última versión."
    exit 1
fi

CURRENT_TAG="(desconocida — sin archivo $VERSION_FILE)"
if [ -f "$VERSION_FILE" ]; then
    CURRENT_TAG=$(cat "$VERSION_FILE")
fi

echo "📌 Versión instalada: $CURRENT_TAG"
echo "🆕 Última versión:    $LATEST_TAG"
echo ""

if [ "$LATEST_TAG" = "$CURRENT_TAG" ]; then
    echo "✅ Ya tienes la última versión instalada ($LATEST_TAG)."
    exit 0
fi

FILENAME="llama-${LATEST_TAG}-ubuntu-rocm-gfx110X-x64.zip"
DOWNLOAD_URL="https://${HOST}/${OWNER}/${REPO}/releases/download/${LATEST_TAG}/${FILENAME}"

echo "⬇️ Descargando versión $LATEST_TAG ($FILENAME)..."
TMP_ZIP="/tmp/$FILENAME"
curl -L --progress-bar "$DOWNLOAD_URL" -o "$TMP_ZIP"

echo "📦 Descomprimiendo en $INSTALL_DIR..."
mkdir -p "$INSTALL_DIR"
rm -rf "${INSTALL_DIR:?}"/*
unzip -q "$TMP_ZIP" -d "$INSTALL_DIR"
rm -f "$TMP_ZIP"

SUBDIR=$(find "$INSTALL_DIR" -mindepth 1 -maxdepth 1 -type d)
if [ -n "$SUBDIR" ] && [ "$(echo "$SUBDIR" | wc -l)" -eq 1 ]; then
    mv "$SUBDIR"/* "$INSTALL_DIR"/
    rmdir "$SUBDIR"
fi

echo "$LATEST_TAG" > "$VERSION_FILE"
echo "🎉 ¡Actualizado a la versión $LATEST_TAG en $INSTALL_DIR!"
