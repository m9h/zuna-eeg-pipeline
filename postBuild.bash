#!/bin/bash
# This file contains bash commands that will be executed at the end of the container build process,
# after all system packages and programming language specific package have been installed.
#
# Note: This file may be removed if you don't need to use it

echo "--- Running Custom Post-Build Script ---"
echo "Installing Anthropic Claude Code CLI..."

#!/bin/bash
set -e

# 1. Run the Anthropic native installer
curl -fsSL https://claude.ai/install.sh | bash

# 2. Symlink the installed binary to a global directory
sudo ln -s $HOME/.local/bin/claude /usr/local/bin/claude

echo "Claude Code installation complete."