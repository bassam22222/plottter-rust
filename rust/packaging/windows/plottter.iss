; Inno Setup: ISCC /DVersion=0.2.1 plottter.iss, with the files to install in the folder "files" beside it.
[Setup]
AppId=bassam22222.plottter-rust
AppName=Plottter
AppVersion={#Version}
AppPublisher=bassam22222
AppPublisherURL=https://github.com/bassam22222/plottter-rust
DefaultDirName={autopf}\Plottter
DisableProgramGroupPage=yes
; For the one who installs it, so no administrator is needed.
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
ChangesAssociations=yes
SetupIconFile=plottter.ico
UninstallDisplayIcon={app}\plottter.exe
OutputDir=.
OutputBaseFilename=plottter-{#Version}-windows-setup
WizardStyle=modern
LicenseFile=files\LICENSE.txt

[Tasks]
Name: desktopicon; Description: "Put an icon on the desktop"

[Files]
Source: "files\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs

[Icons]
Name: "{autoprograms}\Plottter"; Filename: "{app}\plottter.exe"
Name: "{autodesktop}\Plottter"; Filename: "{app}\plottter.exe"; Tasks: desktopicon

[Registry]
Root: HKA; Subkey: "Software\Classes\.plottter"; ValueType: string; ValueData: "Plottter.Project"; Flags: uninsdeletevalue
Root: HKA; Subkey: "Software\Classes\Plottter.Project"; ValueType: string; ValueData: "Plottter project"; Flags: uninsdeletekey
Root: HKA; Subkey: "Software\Classes\Plottter.Project\DefaultIcon"; ValueType: string; ValueData: "{app}\plottter.exe,0"
Root: HKA; Subkey: "Software\Classes\Plottter.Project\shell\open\command"; ValueType: string; ValueData: """{app}\plottter.exe"" ""%1"""

[Run]
Filename: "{app}\plottter.exe"; Description: "Start Plottter"; Flags: nowait postinstall skipifsilent
