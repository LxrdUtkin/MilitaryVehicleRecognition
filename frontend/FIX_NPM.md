# Виправлення помилки npm в PowerShell

## Проблема
PowerShell блокує виконання скриптів npm через обмеження Execution Policy.

## Рішення 1: Змінити Execution Policy (рекомендовано)

Відкрийте PowerShell **як Адміністратор** і виконайте:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Потім перевірте:
```powershell
npm --version
```

## Рішення 2: Використати CMD замість PowerShell

1. Відкрийте **Command Prompt (cmd)** замість PowerShell
2. Виконайте команди:
```cmd
cd C:\Users\user\Desktop\CourseWork\frontend
npm install
npm run dev
```

## Рішення 3: Обійти через npx

```powershell
npx --yes npm install
npx --yes vite
```

## Рішення 4: Використати повний шлях

```powershell
& "C:\Program Files\nodejs\npm.cmd" install
& "C:\Program Files\nodejs\npm.cmd" run dev
```

## Найпростіше рішення

**Просто використайте CMD (Command Prompt) замість PowerShell!**

1. Натисніть `Win + R`
2. Введіть `cmd` і натисніть Enter
3. Виконайте:
```cmd
cd C:\Users\user\Desktop\CourseWork\frontend
npm install
npm run dev
```

