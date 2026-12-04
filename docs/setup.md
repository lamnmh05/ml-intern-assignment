# Prerequisite setup

Install the tools for one route below, then follow [How to run](../README.md#how-to-run). Installation may require administrator access. Docker runs the application without host Python; the native route requires Python 3.11 with `venv`/pip. No broker, database or credentials are needed for this demo.

## Windows PowerShell

Install Git and GNU Make, plus Docker Desktop for the Docker route:

```powershell
winget install --exact --id Git.Git
winget install --exact --id GnuWin32.Make
winget install --exact --id Docker.DockerDesktop
```

Open a new PowerShell window. If Make is missing from PATH, add its default installation directory for this session:

```powershell
$env:Path += ";${env:ProgramFiles(x86)}\GnuWin32\bin"
git --version
make --version
```

**Manual step:** launch Docker Desktop from the Start menu, complete its initial setup and select the WSL 2/Linux-container backend. Enable required virtualization/WSL components and restart if prompted; follow [Docker's Windows instructions](https://docs.docker.com/desktop/setup/install/windows-install/) for your system. Once Docker is running, check:

```powershell
docker info
docker compose version
```

For the **native route**, install Python instead of Docker Desktop:

```powershell
winget install --exact --id Python.Python.3.11
```

Open a new shell, confirm `py -3.11 --version`, then follow the README using `make install PYTHON="py -3.11"`. Git Bash alone does not provide GNU Make.

## Debian 12: Docker route

For a fresh Docker installation, install Git/Make and Docker's packages using its [official Debian repository](https://docs.docker.com/engine/install/debian/):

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

**Manual step:** log out and back in to apply group membership, then check:

```sh
git --version
make --version
docker info
docker compose version
```

These commands target Debian 12. For another distribution or an existing Docker installation, use the matching official installation guide rather than mixing package repositories.

System-tool installation was not replayed during application verification. See the [verification record](verification.md) for the environments and checks actually recorded.
