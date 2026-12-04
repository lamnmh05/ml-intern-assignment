# One-time prerequisites

Choose one platform below, then return to the README quickstart. These commands install system tools and can require administrator access. No credentials or application services need configuration.

## Windows PowerShell

Install Git, GNU Make and Docker Desktop with Windows Package Manager:

```powershell
winget install --exact --id Git.Git
winget install --exact --id GnuWin32.Make
winget install --exact --id Docker.DockerDesktop
```

Open a new PowerShell window. If Make is not already on PATH, add its standard installation directory for this shell:

```powershell
$env:Path += ";${env:ProgramFiles(x86)}\GnuWin32\bin"
Start-Process "$env:ProgramFiles\Docker\Docker\Docker Desktop.exe" -WindowStyle Hidden
git --version
make --version
docker info
docker compose version
```

**Manual step:** finish Docker Desktop's initial setup, enable its WSL 2/Linux-container backend, and restart Windows if requested. Virtualization/WSL requirements depend on your Windows installation; see [Docker's Windows installation instructions](https://docs.docker.com/desktop/setup/install/windows-install/). Wait until `docker info` succeeds before running Make targets. Git Bash alone does not install GNU Make.

For the native route, install Python 3.11 instead of Docker, then open a new shell and run these from the cloned repository:

```powershell
winget install --exact --id Python.Python.3.11
py -3.11 --version
make install PYTHON="py -3.11"
```

## Debian 12, fresh Docker installation

Install Git/Make and Docker's repository/packages, following the [official Debian installation method](https://docs.docker.com/engine/install/debian/):

```sh
sudo apt-get update
sudo apt-get install -y git make ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/debian/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/debian bookworm stable" | sudo tee /etc/apt/sources.list.d/docker.list
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo systemctl start docker
sudo usermod -aG docker "$USER"
```

Log out and back in to apply group membership, then run `docker info` and `docker compose version`. These are Debian 12 instructions, not commands for every Linux distribution. For Ubuntu or an existing Docker installation, follow its matching official installation page instead of mixing repositories. System prerequisite installation was not replayed on this workstation; the application itself was verified in the environments recorded in `verification.md`.
