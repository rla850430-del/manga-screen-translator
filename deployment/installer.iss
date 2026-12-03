#ifndef Edition
  #define Edition "standard"
#endif
#ifndef Version
  #error "Pass /DVersion=<version> matching the release-info.json marker."
#endif
#if Edition == "cuda"
  #define EditionName "NVIDIA CUDA"
  #define EditionSuffix "nvidia-cuda"
  #define AppId "MangaScreenTranslator-CUDA"
#else
  #define EditionName "Standard"
  #define EditionSuffix "standard"
  #define AppId "MangaScreenTranslator-Standard"
#endif
[Setup]
AppId={#AppId}
AppUpdatesURL=https://github.com/rla850430-del/manga-screen-translator/releases/latest
AppName=Manga Screen Translator ({#EditionName})
AppVersion={#Version}
AppPublisher=Manga Screen Translator
AppPublisherURL=https://github.com/rla850430-del/manga-screen-translator
DefaultDirName={localappdata}\Programs\MangaScreenTranslator-{#EditionSuffix}
DefaultGroupName=Manga Screen Translator ({#EditionName})
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
DisableProgramGroupPage=yes
DisableDirPage=no
OutputBaseFilename=MangaScreenTranslator-v{#Version}-windows-x64-{#EditionSuffix}-setup
OutputDir={#OutputDir}
SetupIconFile={#IconFile}
UninstallDisplayIcon={app}\MangaScreenTranslator.exe
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
LanguageDetectionMethod=none
CloseApplications=yes
RestartApplications=no
CloseApplicationsFilter=*.exe,*.dll,*.pyd
#if Edition == "cuda"
DiskSpanning=yes
DiskSliceSize=1800000000
SlicesPerDisk=1
#endif

[Languages]
Name: "korean"; MessagesFile: "compiler:Languages\Korean.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; Flags: unchecked

[Files]
Source: "{#AppSource}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Manga Screen Translator"; Filename: "{app}\MangaScreenTranslator.exe"
Name: "{group}\{cm:UninstallProgram,Manga Screen Translator}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Manga Screen Translator ({#EditionName})"; Filename: "{app}\MangaScreenTranslator.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\MangaScreenTranslator.exe"; Description: "{cm:LaunchProgram,Manga Screen Translator}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Installed runtime files added by incremental updates are also removed.
Type: filesandordirs; Name: "{app}\_internal"
