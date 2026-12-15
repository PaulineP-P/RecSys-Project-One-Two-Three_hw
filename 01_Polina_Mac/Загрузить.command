#!/bin/bash
# macOS / Bash 3.2+. Run next to the original team.bundle.
set -euo pipefail
export GIT_MERGE_AUTOEDIT=no
die() { printf '\n%s\n' "$*" >&2; exit 1; }
mode=push
case "${1:-}" in
  '') ;;
  --check) mode=check ;;
  --pull-request) mode=pr ;;
  *) die "Запуск: /bin/bash Загрузить.command [--check | --pull-request]" ;;
esac
kit=$(cd -P "$(dirname "$0")" && pwd)
bundle="$kit/team.bundle"
[ -f "$bundle" ] || die "Распакуйте архив целиком. Рядом со скриптом нужен team.bundle."
if ! command -v git >/dev/null || ! git --version >/dev/null 2>&1; then
  die "Нужен Git. На Mac выполните xcode-select --install в Терминале, завершите установку и откройте скрипт снова."
fi
if command -v shasum >/dev/null; then
  digest=$(shasum -a 256 < "$bundle")
else
  digest=$(sha256sum < "$bundle")
fi
base=6e564744517da7dc4d9e0ea3b3c301e2190d1628
polina=93a5ec5fca1e8e86bd06765f90d00cdc4b8f0ea2
anya=e1dc803540f0af47d244aa610cf8308bc023be30
valera=8a3e077ae4610eb1b0386f8fb1b205ab669fd275
experiment=5ab1e4b0b4ffe741478c195bef6fc6860dcea7e9
case "${digest%% *}" in
  8fdf86fc1abac3236473c0e2dc9fbb9ca993e17827db8737b5fda039bd10e976)
    owner=polina; role=Полина; ref=polina; parent=$base; rev=$polina
    message='June profile and asset-name controls' ;;
  5382a7f5ce170cd986044f7bf58b098748403699768fb08e2b001f2ccc3be9d4)
    owner=anya; role=Аня; ref=anya; parent=$polina; rev=$anya
    message='Verify June investor rankings and evidence citations' ;;
  5086e639123686601f7844505318649642237deb1ab1746fd97bde15db4dbfa3)
    owner=valera; role=Валера; ref=roles15; parent=$anya; rev=$valera
    message='Submit official GSB experiment, paper and defence' ;;
  *) die "Неизвестный или повреждённый team.bundle. Распакуйте исходный архив заново." ;;
esac
web=https://github.com/PaulineP-P/RecSys-Project-One-Two-Three_hw
printf 'Пакет: %s\nРепозиторий: %s\n' "$role" "$web"
tmpbase=$(cd -P "${TMPDIR:-/tmp}" && pwd)
work=$(mktemp -d "$tmpbase/gsb-upload.XXXXXXXX")
cleanup() {
  cd / || return
  case "$work" in
    "$tmpbase"/gsb-upload.????????) if [ "$(uname -s)" = Darwin ]; then /bin/rm -rf -- "$work"; fi ;;
  esac
}
trap cleanup EXIT
trap 'exit 130' INT TERM
cd "$work"
git init -q
git config --local core.autocrlf false
git fetch -q "$bundle" "refs/heads/handoff/$ref:refs/heads/prepared"
[ "$(git rev-parse prepared)" = "$rev" ] || die "Неверная версия пакета."
git remote add origin "$web.git"
if command -v gh >/dev/null && gh auth status --hostname github.com >/dev/null 2>&1; then
  git config --local credential.https://github.com.helper ''
  git config --local --add credential.https://github.com.helper '!gh auth git-credential'
  actor=$(gh api user --jq .login 2>/dev/null || true)
  if [ -n "$actor" ]; then printf 'GitHub: %s\n' "$actor"; fi
fi
git fetch -q origin refs/heads/main:refs/remotes/origin/main || die "Не удалось прочитать main. Проверьте сеть и доступ к репозиторию."
git merge-base --is-ancestor "$base" origin/main || die "История main изменилась. Остановлено до проверки."
git checkout -q -b upload origin/main
git diff --name-only "$parent" "$rev" > "$work/.git/gsb-paths"
if [ "$owner" = valera ]; then
  git diff --name-only "$base" "$anya" > "$work/.git/gsb-team"
  while IFS= read -r p; do
    if ! git diff --quiet "$anya" origin/main -- "$p"; then
      die "Сначала проверьте публикации Полины и Ани в main. Отсутствует или отличается $p"
    fi
  done < "$work/.git/gsb-team"
fi
pending=0
while IFS= read -r p; do
  if git diff --quiet "$rev" origin/main -- "$p"; then continue; fi
  if ! git diff --quiet "$parent" origin/main -- "$p"; then
    die "В main своя версия $p. Остановлено без отправки, чтобы сохранить правки."
  fi
  printf '  %s\n' "$p"
  pending=$((pending+1))
done < "$work/.git/gsb-paths"
if [ "$pending" = 0 ]; then
  if [ "$owner" != valera ] || git merge-base --is-ancestor "$experiment" origin/main; then
    printf 'Всё уже опубликовано в main. Повторный коммит не нужен.\n'
    exit 0
  fi
  printf 'Файлы на месте. Нужно включить коммит эксперимента в историю.\n'
fi
if [ "$mode" = check ]; then printf 'Проверка завершена. Файлов к обновлению: %s. Ничего не отправлено.\n' "$pending"; exit 0; fi
name=$(git config --get user.name || true)
email=$(git config --get user.email || true)
if [ -z "$name" ]; then read -r -p "Имя автора коммита: " name; fi
if [ -z "$email" ]; then read -r -p "Email автора коммита (можно GitHub noreply): " email; fi
[ -n "$name" ] && [ -n "$email" ] || die "Нужны имя и email для коммита."
git config --local user.name "$name"
git config --local user.email "$email"
printf 'Автор коммита: %s <%s>\n' "$name" "$email"
if [ "$owner" = valera ]; then
  git merge --no-edit prepared || die "Слияние не удалось. В GitHub ничего не отправлено."
  git merge-base --is-ancestor "$experiment" HEAD || die "Коммит эксперимента не найден."
else
  git cherry-pick --no-commit "$rev" || die "Не удалось применить изменения. В GitHub ничего не отправлено."
  git commit -q -m "$message"
fi
while IFS= read -r p; do
  git diff --quiet "$rev" HEAD -- "$p" || die "Проверка не прошла для $p. Публикация отменена."
done < "$work/.git/gsb-paths"
git diff --name-only origin/main HEAD > "$work/.git/gsb-actual"
while IFS= read -r p; do
  grep -Fqx -- "$p" "$work/.git/gsb-paths" || die "Лишний файл $p. Отправка отменена."
done < "$work/.git/gsb-actual"
target=main
if [ "$mode" = pr ]; then target="gsb-upload-$owner"; fi
printf '\nОтправка в %s. Если GitHub запросит пароль по HTTPS, нужен токен GitHub с правом записи в репозиторий.\n' "$target"
if ! git push origin "HEAD:refs/heads/$target"; then
  die "GitHub отклонил отправку. Проверьте доступ и состояние main. Для защищённой main используйте --pull-request."
fi
tip=$(git rev-parse HEAD)
published=$(git ls-remote origin "refs/heads/$target") || die "Push прошёл, но проверить ветку не удалось. Проверьте GitHub."
[ "${published%%[[:space:]]*}" = "$tip" ] || die "Ветка изменилась после push. Проверьте её в GitHub."
printf '\nГотово. Ветка %s проверена.\n%s/commit/%s\n' "$target" "$web" "$tip"
if [ "$mode" = pr ]; then
  printf 'Создайте pull request и выберите Create a merge commit:\n%s/compare/main...%s\n' "$web" "$target"
elif [ "$owner" = valera ]; then
  printf 'Коммит эксперимента: %s/tree/%s/Team_Final\n' "$web" "$experiment"
fi

