@echo off
setlocal

if "%__MVNW_ARG0_NAME__%"=="" (set "BASE_DIR=%~dp0") else (set "BASE_DIR=%__MVNW_ARG0_NAME__%\")
set "MAVEN_PROJECTBASEDIR=%BASE_DIR:~0,-1%"

if defined JAVA_HOME (
  set "JAVA_HOME=%JAVA_HOME:"=%"
  set "JAVA=%JAVA_HOME%\bin\java.exe"
) else (
  set "JAVA=java"
)

set "WRAPPER_JAR=%BASE_DIR%.mvn\wrapper\maven-wrapper.jar"
set "WRAPPER_LAUNCHER=org.apache.maven.wrapper.MavenWrapperMain"
set "WRAPPER_JAR_URL=https://repo.maven.apache.org/maven2/org/apache/maven/wrapper/maven-wrapper/3.3.2/maven-wrapper-3.3.2.jar"

if not exist "%WRAPPER_JAR%" (
  echo Downloading %WRAPPER_JAR_URL%
  if not exist "%BASE_DIR%.mvn\wrapper" mkdir "%BASE_DIR%.mvn\wrapper"
  powershell -NoProfile -Command "Invoke-WebRequest -Uri '%WRAPPER_JAR_URL%' -OutFile '%WRAPPER_JAR%'"
)

"%JAVA%" %MAVEN_OPTS% -classpath "%WRAPPER_JAR%" "-Dmaven.multiModuleProjectDirectory=%MAVEN_PROJECTBASEDIR%" %WRAPPER_LAUNCHER% %MAVEN_CONFIG% %*