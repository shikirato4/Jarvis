# JARVIS — Tauri 2 Desktop App + Click-Through Overlay

Shell nativo en **Tauri 2 (Rust + WebView2)** que preserva la paleta y estética exacta de `JarvisPalette` (`#131313`, `#0e0e0e`, `#1c1b1b`, `#00daf3`, `Consolas` / `Inter`) y añade una **segunda ventana overlay transparente *click-through*** conectada a `http://127.0.0.1:8765/overlay/client`.

## Requisitos en Windows
1. Node.js 22+ (ya instalado).
2. Rust (`rustup` + MSVC Build Tools):
   ```powershell
   winget install Rustlang.Rustup
   ```

## Ejecutar en desarrollo
1. Levanta el núcleo Python de JARVIS:
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn jarvis.api.app:create_api_app --factory --host 127.0.0.1 --port 8765
   ```
2. En otra terminal:
   ```powershell
   cd desktop\tauri-app
   npm install
   npm run dev
   ```

## Compilar instalador nativo (.exe / .msi)
```powershell
cd desktop\tauri-app
npm run build
```
