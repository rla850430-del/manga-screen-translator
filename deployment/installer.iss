#ifndef Edition
  #define Edition "standard"
#endif
#ifndef Version
  #error "Pass /DVersion=<version> matching the release-info.json marker."
#endif
#ifndef OutputBase
  #error "Pass /DOutputBase=<file name>; deployment/package_release.py takes it from app/editions.py."
#endif
; AppId and the install folder identify an existing installation: never rename them.
#if Edition == "cuda"
  ; Kept as before: a new name would leave the old desktop shortcut behind.
  #define EditionName "NVIDIA CUDA"
  #define InstallFolder "MangaScreenTranslator-nvidia-cuda"
  #define AppId "MangaScreenTranslator-CUDA"
  #define Repository "manga-screen-translator-nvidia"
#elif Edition == "rocm"
  #define EditionName "AMD ROCm"
  ; Short: the ROCm runtime has 174-character paths and Windows stops at 260.
  #define InstallFolder "MST-AMD-ROCm"
  #define AppId "MangaScreenTranslator-ROCm"
  #define Repository "manga-screen-translator-amd-rocm"
#else
  #define EditionName "Standard"
  #define InstallFolder "MangaScreenTranslator-standard"
  #define AppId "MangaScreenTranslator-Standard"
  #define Repository "manga-screen-translator"
#endif
[Setup]
AppId={#AppId}
AppUpdatesURL=https://github.com/rla850430-del/{#Repository}/releases/latest
AppName=Manga Screen Translator ({#EditionName})
AppVersion={#Version}
AppPublisher=Manga Screen Translator
AppPublisherURL=https://github.com/rla850430-del/{#Repository}
DefaultDirName={localappdata}\Programs\{#InstallFolder}
DefaultGroupName=Manga Screen Translator ({#EditionName})
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
DisableProgramGroupPage=yes
DisableDirPage=no
OutputBaseFilename={#OutputBase}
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
#if Edition != "standard"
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
