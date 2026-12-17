@echo off
setlocal EnableExtensions

call "%~dp0sima-pcie-host-env.cmd"
if not "%errorlevel%"=="0" exit /b %errorlevel%

rem System tools by full path: cmd.exe searches the current directory first.
"%SystemRoot%\System32\where.exe" ssh.exe >nul 2>nul
if not "%errorlevel%"=="0" (
  1>&2 echo Neat PCIe host: Windows OpenSSH client was not found.
  exit /b 10
)

rem Each SiMa PCIe card (PCI vendor 1F06) has a SiMa.ai Virtual Ethernet Adapter child device
rem (hardware ID SIMA_BUS\VirtualNetAdapter), the host's network link to the card, as
rem neat_pcie_status.py on Linux expects a network interface on each card's PCI function.
rem Only its SiMaNetAdapter driver is test-signed. Secure Boot and test-signing are read
rem without elevation: SystemStartOptions replaces bcdedit, and Confirm-SecureBootUEFI may
rem be refused.
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -NonInteractive -Command "$devices = @(Get-PnpDevice -PresentOnly -ErrorAction SilentlyContinue); $cards = @($devices | Where-Object { $_.InstanceId -like 'PCI\VEN_1F06&*' }); $blocked = $false; $failures = @(foreach ($card in $cards) { $children = @((Get-PnpDeviceProperty -InstanceId $card.InstanceId -KeyName DEVPKEY_Device_Children -ErrorAction SilentlyContinue).Data); $adapters = @($devices | Where-Object { $children -contains $_.InstanceId -and $_.HardwareID -contains 'SIMA_BUS\VirtualNetAdapter' }); if (-not $adapters) { 'the card ' + $card.InstanceId + ' has no SiMa.ai Virtual Ethernet Adapter' + $(if ([int]$card.ConfigManagerErrorCode -ne 0) { '; the card device has problem code ' + [int]$card.ConfigManagerErrorCode }) + '. Reinstall the Platform package with sima-cli install drivers/windows from PowerShell started as administrator, then shut the host down and power it on.' }; foreach ($adapter in $adapters) { $code = [int]$adapter.ConfigManagerErrorCode; if ($code -eq 52) { $blocked = $true; $adapter.FriendlyName + ' (' + $adapter.InstanceId + ') is blocked: Windows did not load its SiMaNetAdapter driver because the driver is not Microsoft-signed (problem code 52). Turn Secure Boot off and turn test-signing on (bcdedit /set testsigning on from PowerShell started as administrator, then restart), or install a Platform package with a signed SiMaNetAdapter driver.' } elseif ($code -ne 0) { $adapter.FriendlyName + ' (' + $adapter.InstanceId + ') is not working (problem code ' + $code + '). See the device in Device Manager, or reinstall the Platform package with sima-cli install drivers/windows from PowerShell started as administrator.' } } }); if (-not $cards) { [Console]::Error.WriteLine('Neat PCIe host: no working SiMa.ai MLA Device. Install the Platform package with sima-cli install drivers/windows. Its test-signed SiMaNetAdapter driver loads only with Secure Boot off and test-signing on.') }; foreach ($failure in $failures) { [Console]::Error.WriteLine('Neat PCIe host: ' + $failure) }; if ($blocked -or -not $cards) { try { $secureBoot = if (Confirm-SecureBootUEFI -ErrorAction Stop) { 'on' } else { 'off' } } catch { $secureBoot = 'unknown, run Confirm-SecureBootUEFI from an elevated PowerShell to check' }; try { $testSigning = if ((Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control' -ErrorAction Stop).SystemStartOptions -match 'TESTSIGNING') { 'on' } else { 'off' } } catch { $testSigning = 'unknown, run bcdedit from an elevated PowerShell to check' }; [Console]::Error.WriteLine('Neat PCIe host: Secure Boot: ' + $secureBoot + '; test-signing: ' + $testSigning + '.') }; if ($failures) { exit 1 }"
if not "%errorlevel%"=="0" exit /b 13

rem Service status names are not translated; service-control text is.
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -NonInteractive -Command "if ((Get-Service -Name SiMaMlaDaemon -ErrorAction Stop).Status -ne 'Running') { exit 1 }" >nul 2>nul
if not "%errorlevel%"=="0" (
  1>&2 echo Neat PCIe host: SiMaMlaDaemon is not running.
  exit /b 11
)

"%GSTREAMER_ROOT_X86_64%\bin\gst-inspect-1.0.exe" "%SIMA_PCIE_HOST_ROOT%\bin\gstreamer-1.0\gstneatpciehost.dll" >nul
if not "%errorlevel%"=="0" (
  1>&2 echo Neat PCIe host: the installed neatpciehost GStreamer plug-in did not load.
  exit /b 12
)

echo Neat PCIe host prerequisites: PASS
echo Install root: %SIMA_PCIE_HOST_ROOT%
echo GStreamer root: %GSTREAMER_ROOT_X86_64%
echo Platform runtime: %SIMA_WINDOWS_PLATFORM_RUNTIME_DIR%
rem The installers add no PATH entry; print the full PowerShell command.
echo To show the host and card software, run in PowerShell:
echo ^& "%SIMA_PCIE_HOST_ROOT%\bin\neat.cmd"
exit /b 0
