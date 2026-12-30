//! Readable places in six zones. The labels are also what the agent on the machine reads to choose the nearest model storage.
use icepick_model::{Place, Zone};

/// `code name`, by zone.
const COUNTRIES: [(Zone, &str); 6] = [
    (
        Zone::Africa,
        "AO Angola|BW Botswana|CI Ivory Coast|CM Cameroon|DZ Algeria|EG Egypt|ET Ethiopia|GH Ghana|KE Kenya|LY Libya|MA Morocco|\
         MG Madagascar|MU Mauritius|MZ Mozambique|NA Namibia|NG Nigeria|RE Reunion|RW Rwanda|SD Sudan|SN Senegal|TN Tunisia|\
         TZ Tanzania|UG Uganda|ZA South Africa|ZM Zambia|ZW Zimbabwe",
    ),
    (
        Zone::America,
        "AR Argentina|BB Barbados|BM Bermuda|BO Bolivia|BR Brazil|BS Bahamas|BZ Belize|CA Canada|CL Chile|CO Colombia|CR Costa Rica|\
         CU Cuba|CW Curacao|DO Dominican Republic|EC Ecuador|GL Greenland|GT Guatemala|GY Guyana|HN Honduras|HT Haiti|JM Jamaica|\
         KY Cayman Islands|MX Mexico|NI Nicaragua|PA Panama|PE Peru|PR Puerto Rico|PY Paraguay|SR Suriname|SV El Salvador|\
         TT Trinidad and Tobago|US United States|UY Uruguay|VE Venezuela",
    ),
    (
        Zone::Asia,
        "AF Afghanistan|AM Armenia|AZ Azerbaijan|BD Bangladesh|BN Brunei|BT Bhutan|CN China|GE Georgia|HK Hong Kong|ID Indonesia|\
         IN India|JP Japan|KG Kyrgyzstan|KH Cambodia|KR South Korea|KZ Kazakhstan|LA Laos|LK Sri Lanka|MM Myanmar|MN Mongolia|\
         MO Macao|MV Maldives|MY Malaysia|NP Nepal|PH Philippines|PK Pakistan|SG Singapore|TH Thailand|TJ Tajikistan|\
         TM Turkmenistan|TW Taiwan|UZ Uzbekistan|VN Vietnam",
    ),
    (
        Zone::Europe,
        "AD Andorra|AL Albania|AT Austria|BA Bosnia and Herzegovina|BE Belgium|BG Bulgaria|BY Belarus|CH Switzerland|CY Cyprus|\
         CZ Czechia|DE Germany|DK Denmark|EE Estonia|ES Spain|FI Finland|FO Faroe Islands|FR France|GB United Kingdom|GI Gibraltar|\
         GR Greece|HR Croatia|HU Hungary|IE Ireland|IM Isle of Man|IS Iceland|IT Italy|JE Jersey|LI Liechtenstein|LT Lithuania|\
         LU Luxembourg|LV Latvia|MC Monaco|MD Moldova|ME Montenegro|MK North Macedonia|MT Malta|NL Netherlands|NO Norway|PL Poland|\
         PT Portugal|RO Romania|RS Serbia|RU Russia|SE Sweden|SI Slovenia|SK Slovakia|SM San Marino|UA Ukraine|XK Kosovo",
    ),
    (
        Zone::MiddleEast,
        "AE United Arab Emirates|BH Bahrain|IL Israel|IQ Iraq|IR Iran|JO Jordan|KW Kuwait|LB Lebanon|OM Oman|PS Palestine|QA Qatar|\
         SA Saudi Arabia|SY Syria|TR Turkey|YE Yemen",
    ),
    (
        Zone::Oceania,
        "AU Australia|FJ Fiji|GU Guam|NC New Caledonia|NZ New Zealand|PF French Polynesia|PG Papua New Guinea",
    ),
];

/// `country` is a code or, if the provider has none, a name. The region counts only in the two countries that are
/// as wide as a continent and that our users know by state.
pub fn place(region: &str, country: &str) -> Place {
    let (region, country) = (clean(region), clean(country));
    let Some((zone, code, name)) = find(&country) else {
        // Lium knows only the part of the world of some machines.
        let zone = Zone::ALL.into_iter().find(|z| country.ends_with(z.name()));
        return Place { label: country, zone };
    };
    let label = match code {
        _ if region.is_empty() || region == name || region.eq_ignore_ascii_case(code) => name.into(),
        "US" => format!("{region}, US"),
        "CA" => format!("{region}, Canada"),
        _ => name.into(),
    };
    Place { label, zone: Some(zone) }
}

fn find(country: &str) -> Option<(Zone, &'static str, &'static str)> {
    let mut all = COUNTRIES
        .iter()
        .flat_map(|(zone, list)| list.split('|').map(move |line| (*zone, line)));
    all.find_map(|(zone, line)| {
        let (code, name) = line.split_once(' ')?;
        let same = |text: &str| country.eq_ignore_ascii_case(text);
        (same(code) || same(name)).then_some((zone, code, name))
    })
}

/// The text of a provider ends up on the screen and in the settings of the machine: only letters and what stands between them.
fn clean(text: &str) -> String {
    let text = text.trim().trim_start_matches("The ");
    text.chars()
        .filter(|c| c.is_alphabetic() || " -.".contains(*c))
        .take(40)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn at(region: &str, country: &str) -> (String, Option<Zone>) {
        let place = place(region, country);
        (place.label, place.zone)
    }
    #[test]
    fn places_read_like_a_person_would_say_them() {
        for (region, country, label, zone) in [
            ("Texas", "US", "Texas, US", Some(Zone::America)),
            ("", "US", "United States", Some(Zone::America)),
            ("United States", "US", "United States", Some(Zone::America)),
            ("Ontario", "CA", "Ontario, Canada", Some(Zone::America)),
            ("South Korea", "KR", "South Korea", Some(Zone::Asia)),
            ("Henan", "CN", "China", Some(Zone::Asia)),
            ("The Netherlands", "NL", "Netherlands", Some(Zone::Europe)),
            ("", "The Netherlands", "Netherlands", Some(Zone::Europe)),
            ("Türkiye", "TR", "Turkey", Some(Zone::MiddleEast)),
            ("Gauteng", "ZA", "South Africa", Some(Zone::Africa)),
            ("", "NZ", "New Zealand", Some(Zone::Oceania)),
            ("", "Asia", "Asia", Some(Zone::Asia)),
            ("", "North America", "North America", Some(Zone::America)),
            ("Atlantis", "XX", "XX", None),
            ("", "", "", None),
        ] {
            assert_eq!(at(region, country), (label.into(), zone), "{region}, {country}");
        }
    }
    #[test]
    fn foreign_text_is_harmless() {
        assert_eq!(at("Texas\n\"$(id)\";", "US").0, "Texasid, US");
        assert_eq!(at("", &"x".repeat(500)).0.len(), 40);
    }
    #[test]
    fn every_country_is_listed_once() {
        let codes: Vec<&str> = COUNTRIES
            .iter()
            .flat_map(|(_, list)| list.split('|'))
            .map(|line| &line[..3])
            .collect();
        let unique: std::collections::HashSet<_> = codes.iter().collect();
        assert_eq!(unique.len(), codes.len());
        assert!(
            codes
                .iter()
                .all(|c| c.as_bytes()[2] == b' ' && c[..2].bytes().all(|b| b.is_ascii_uppercase()))
        );
    }
}
