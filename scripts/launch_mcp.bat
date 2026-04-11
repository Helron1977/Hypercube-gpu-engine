@echo off
pushd "%~dp0.."
node.exe "dist/mcp_bundle.min.js"
popd
