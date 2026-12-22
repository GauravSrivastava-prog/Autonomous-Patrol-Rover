class PatrolRover < Formula
  include Language::Python::Virtualenv

  desc "Autonomous AI Vision Patrol Rover with 3D Chase Camera & GTA Minimap HUD"
  homepage "https://github.com/GauravSrivastava-prog/Autonomous-Patrol-Rover"
  url "https://github.com/GauravSrivastava-prog/Autonomous-Patrol-Rover/archive/refs/tags/v2.0.0.tar.gz"
  # After pushing tag v2.0.0, compute with:
  #   curl -sL https://github.com/GauravSrivastava-prog/Autonomous-Patrol-Rover/archive/refs/tags/v2.0.0.tar.gz | shasum -a 256
  sha256 "REPLACE_WITH_V2_0_0_RELEASE_TARBALL_SHA256"
  version "2.0.0"
  license "MIT"

  depends_on "python@3.12"
  depends_on "uv"

  def install
    virtualenv_install_with_resources
  end

  def caveats
    <<~EOS
      Autonomous Patrol Rover CLI has been installed cleanly without bundling
      ~100 fragile PyPI ML/native source builds inside the Homebrew sandbox.

      macOS Two-Command Setup Flow:
        Command 1 (done):
          brew tap gauravsrivastava-prog/patrol-rover https://github.com/GauravSrivastava-prog/Autonomous-Patrol-Rover && brew install patrol-rover

        Command 2 (run once in a new Terminal tab/window to install HUD + PyTorch MPS + YOLOv8 + CLIP):
          uv pip install --python "#{opt_libexec}/bin/python" fastapi "uvicorn[standard]" opencv-python-headless "numpy>=1.26.0,<2.0.0" pillow websockets torch torchvision ultralytics transformers

      Then launch from anywhere:
        patrol-rover

      Tip: For single-command cross-platform execution via uv without Homebrew:
        uvx --from git+https://github.com/GauravSrivastava-prog/Autonomous-Patrol-Rover.git patrol-rover
    EOS
  end

  test do
    assert_match "Autonomous Patrol Rover", shell_output("#{bin}/patrol-rover --help")
  end
end
