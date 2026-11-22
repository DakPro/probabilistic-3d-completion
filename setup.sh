#!/bin/zsh

if ! command -v uv >/dev/null 2>&1; then
  read -r -p "UV package manager is recommended, I don't see it installed.
   Do you consent for installation?[y/n]" reply
  case "$reply" in
    y)
      curl -LsSf https://astral.sh/uv/install.sh | sh
      export PATH="$HOME/.local/bin:$PATH"
      ;;
    *)
      exit 1
      ;;
  esac
fi

uv venv
uv venv --python 3.12
uv pip install -r requirements.txt scripts-PC/requirements.txt


