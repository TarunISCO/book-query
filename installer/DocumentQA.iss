[Setup]
AppId=DocumentQA-Local
AppName=Document Q&A
AppVersion=1.0.0
DefaultDirName={localappdata}\Programs\Document QA
DefaultGroupName=Document Q&A
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.22000
UninstallDisplayIcon={app}\Document-QA.exe
OutputDir=..\dist
OutputBaseFilename=Document-QA-Setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern

[Files]
Source: "..\dist\Document-QA\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\Document Q&A"; Filename: "{app}\Document-QA.exe"; WorkingDir: "{app}"

[Run]
Filename: "{app}\Document-QA.exe"; Description: "Open Document Q&&A"; Flags: nowait postinstall skipifsilent
