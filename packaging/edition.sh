# For `source`: which Icepick is packed. `ICEPICK_EDITION=dev` is Icepick Dev, not set is Icepick. The values are those of
# crates/model/src/edition.rs, so the packages and the programs in them cannot say different things.
case ${ICEPICK_EDITION:-} in
  "") edition=ICEPICK ;;
  dev) edition=DEV ;;
  *) echo "FAILED: ICEPICK_EDITION is dev, or not set" >&2; exit 1 ;;
esac
of_edition() {  # <name of a value>
  local value; value=$(sed -n "/^pub const $edition: /,/^};/s/^    $1: \"\(.*\)\",\$/\1/p" crates/model/src/edition.rs)
  [[ -n $value ]] || { echo "FAILED: crates/model/src/edition.rs does not say $1" >&2; return 1; }
  echo "$value"
}
app_name=$(of_edition name) && bundle_id=$(of_edition bundle) && edition_id=$(of_edition id) || exit 1
# The beginning of the names of the files for a Mac.
package=${app_name// /-}
# The beginning of the names of standalone CLI packages (`icepick-cli` or `icepick-dev-cli`).
cli_pkg=${edition_id}-cli
