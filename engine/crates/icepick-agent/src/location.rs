//! Maps the GPU host's reported location to the nearest model bucket.
//!
//! This only picks the first route. A wrong or missing answer costs a few seconds,
//! because measured chunks replace it, so the table stays small: country, plus the
//! state or province for the US and Canada.

/// Region labels, as in the bucket names.
pub const WEUR: &str = "weur";
pub const ENAM: &str = "enam";
pub const WNAM: &str = "wnam";
pub const APAC: &str = "apac";

/// US states nearer to a west coast bucket than to an east coast one.
const US_WEST: &[(&str, &str)] = &[
    ("AK", "ALASKA"),
    ("AZ", "ARIZONA"),
    ("CA", "CALIFORNIA"),
    ("CO", "COLORADO"),
    ("HI", "HAWAII"),
    ("ID", "IDAHO"),
    ("MT", "MONTANA"),
    ("NM", "NEW MEXICO"),
    ("NV", "NEVADA"),
    ("OR", "OREGON"),
    ("UT", "UTAH"),
    ("WA", "WASHINGTON"),
    ("WY", "WYOMING"),
];
const CA_WEST: &[(&str, &str)] = &[("AB", "ALBERTA"), ("BC", "BRITISH COLUMBIA"), ("YT", "YUKON")];
const AMERICAS: &[(&str, &str)] = &[
    ("AR", "ARGENTINA"),
    ("BO", "BOLIVIA"),
    ("BR", "BRAZIL"),
    ("CL", "CHILE"),
    ("CO", "COLOMBIA"),
    ("CR", "COSTA RICA"),
    ("DO", "DOMINICAN REPUBLIC"),
    ("EC", "ECUADOR"),
    ("GT", "GUATEMALA"),
    ("HN", "HONDURAS"),
    ("JM", "JAMAICA"),
    ("MX", "MEXICO"),
    ("NI", "NICARAGUA"),
    ("PA", "PANAMA"),
    ("PE", "PERU"),
    ("PR", "PUERTO RICO"),
    ("PY", "PARAGUAY"),
    ("SV", "EL SALVADOR"),
    ("TT", "TRINIDAD AND TOBAGO"),
    ("UY", "URUGUAY"),
    ("VE", "VENEZUELA"),
];
const ASIA_PACIFIC: &[(&str, &str)] = &[
    ("AU", "AUSTRALIA"),
    ("BD", "BANGLADESH"),
    ("BN", "BRUNEI"),
    ("CN", "CHINA"),
    ("HK", "HONG KONG"),
    ("ID", "INDONESIA"),
    ("IN", "INDIA"),
    ("JP", "JAPAN"),
    ("KH", "CAMBODIA"),
    ("KR", "SOUTH KOREA"),
    ("KR", "REPUBLIC OF KOREA"),
    ("KR", "KOREA"),
    ("LA", "LAOS"),
    ("LK", "SRI LANKA"),
    ("MM", "MYANMAR"),
    ("MN", "MONGOLIA"),
    ("MO", "MACAO"),
    ("MO", "MACAU"),
    ("MY", "MALAYSIA"),
    ("NP", "NEPAL"),
    ("NZ", "NEW ZEALAND"),
    ("PH", "PHILIPPINES"),
    ("PK", "PAKISTAN"),
    ("SG", "SINGAPORE"),
    ("TH", "THAILAND"),
    ("TW", "TAIWAN"),
    ("VN", "VIETNAM"),
    ("VN", "VIET NAM"),
];
/// Europe, the Middle East and Africa. The client drops the umlaut from "Türkiye".
const EMEA: &[(&str, &str)] = &[
    ("AD", "ANDORRA"),
    ("AE", "UNITED ARAB EMIRATES"),
    ("AL", "ALBANIA"),
    ("AM", "ARMENIA"),
    ("AT", "AUSTRIA"),
    ("AZ", "AZERBAIJAN"),
    ("BA", "BOSNIA AND HERZEGOVINA"),
    ("BE", "BELGIUM"),
    ("BG", "BULGARIA"),
    ("BH", "BAHRAIN"),
    ("BY", "BELARUS"),
    ("CH", "SWITZERLAND"),
    ("CY", "CYPRUS"),
    ("CZ", "CZECHIA"),
    ("CZ", "CZECH REPUBLIC"),
    ("DE", "GERMANY"),
    ("DK", "DENMARK"),
    ("DZ", "ALGERIA"),
    ("EE", "ESTONIA"),
    ("EG", "EGYPT"),
    ("ES", "SPAIN"),
    ("FI", "FINLAND"),
    ("FR", "FRANCE"),
    ("GB", "UNITED KINGDOM"),
    ("GB", "GREAT BRITAIN"),
    ("GE", "GEORGIA"),
    ("GR", "GREECE"),
    ("HR", "CROATIA"),
    ("HU", "HUNGARY"),
    ("IE", "IRELAND"),
    ("IL", "ISRAEL"),
    ("IS", "ICELAND"),
    ("IT", "ITALY"),
    ("JO", "JORDAN"),
    ("KE", "KENYA"),
    ("KW", "KUWAIT"),
    ("KZ", "KAZAKHSTAN"),
    ("LI", "LIECHTENSTEIN"),
    ("LT", "LITHUANIA"),
    ("LU", "LUXEMBOURG"),
    ("LV", "LATVIA"),
    ("MA", "MOROCCO"),
    ("MC", "MONACO"),
    ("MD", "MOLDOVA"),
    ("ME", "MONTENEGRO"),
    ("MK", "NORTH MACEDONIA"),
    ("MT", "MALTA"),
    ("NG", "NIGERIA"),
    ("NL", "NETHERLANDS"),
    ("NL", "THE NETHERLANDS"),
    ("NO", "NORWAY"),
    ("OM", "OMAN"),
    ("PL", "POLAND"),
    ("PT", "PORTUGAL"),
    ("QA", "QATAR"),
    ("RO", "ROMANIA"),
    ("RS", "SERBIA"),
    ("RU", "RUSSIA"),
    ("RU", "RUSSIAN FEDERATION"),
    ("SA", "SAUDI ARABIA"),
    ("SE", "SWEDEN"),
    ("SI", "SLOVENIA"),
    ("SK", "SLOVAKIA"),
    ("TN", "TUNISIA"),
    ("TR", "TURKEY"),
    ("TR", "TURKIYE"),
    ("TR", "TRKIYE"),
    ("UA", "UKRAINE"),
    ("UK", "UNITED KINGDOM"),
    ("XK", "KOSOVO"),
    ("ZA", "SOUTH AFRICA"),
];

/// Second names of a country are extra rows.
fn listed(table: &[(&str, &str)], place: &str) -> bool {
    table.iter().any(|(code, name)| place == *code || place == *name)
}

/// Accepts RunPod data centers (`US-TX-3`, `EU-RO-1`, `CA-MTL-1`), Vast geolocations
/// (`Texas, US`), Lium's `state, country` and bare country codes.
pub fn nearest(location: &str) -> Option<&'static str> {
    let text = location.trim().to_ascii_uppercase();
    if let Some((place, country)) = text.rsplit_once(',') {
        return by_country(country.trim(), place.trim());
    }
    let mut parts = text.split('-');
    let area = parts.next()?.trim();
    let place = parts.next().unwrap_or_default().trim();
    match area {
        // RunPod prefixes a continent and then names the country.
        "EU" | "EUR" => Some(WEUR),
        "AP" | "APAC" | "OC" | "SEA" => Some(APAC),
        _ => by_country(area, place),
    }
}
fn by_country(country: &str, place: &str) -> Option<&'static str> {
    match country {
        "US" | "USA" | "UNITED STATES" if listed(US_WEST, place) => Some(WNAM),
        "CA" | "CANADA" if listed(CA_WEST, place) => Some(WNAM),
        // Without a state the east is the better guess: most hosts are there.
        "US" | "USA" | "UNITED STATES" | "CA" | "CANADA" => Some(ENAM),
        c if listed(AMERICAS, c) => Some(ENAM),
        c if listed(ASIA_PACIFIC, c) => Some(APAC),
        c if listed(EMEA, c) => Some(WEUR),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn provider_formats_map_to_the_nearest_bucket() {
        for (location, want) in [
            // RunPod data center IDs.
            ("US-TX-3", ENAM),
            ("US-GA-1", ENAM),
            ("US-CA-2", WNAM),
            ("US-WA-1", WNAM),
            ("EU-RO-1", WEUR),
            ("EUR-IS-1", WEUR),
            ("CA-MTL-1", ENAM),
            ("AP-JP-1", APAC),
            ("OC-AU-1", APAC),
            // Vast geolocations.
            ("Texas, US", ENAM),
            ("California, US", WNAM),
            ("British Columbia, CA", WNAM),
            ("Quebec, CA", ENAM),
            ("Georgia, US", ENAM),
            ("Georgia, GE", WEUR),
            ("Sweden, SE", WEUR),
            (", US", ENAM),
            // Lium and bare countries.
            ("oregon, us", WNAM),
            ("US", ENAM),
            ("CA", ENAM),
            ("SG", APAC),
            ("BR", ENAM),
            ("AE", WEUR),
            // Lium without a country code.
            ("Finland", WEUR),
            ("Uusimaa, Finland", WEUR),
            ("United States", ENAM),
            ("Oregon, United States", WNAM),
            ("Canada", ENAM),
            ("South Korea", APAC),
            ("Czech Republic", WEUR),
            ("Brazil", ENAM),
        ] {
            assert_eq!(nearest(location), Some(want), "{location}");
        }
    }
    #[test]
    fn unknown_places_give_no_preference() {
        for location in ["", " ", "-", ",", "XX", "Atlantis", "Somewhere, ZZ", "AQ"] {
            assert_eq!(nearest(location), None, "{location}");
        }
    }
    #[test]
    fn every_country_has_a_name_and_one_region() {
        let mut regions = std::collections::HashMap::new();
        for (table, want) in [(AMERICAS, ENAM), (ASIA_PACIFIC, APAC), (EMEA, WEUR)] {
            for (code, name) in table {
                assert_eq!(code.len(), 2);
                for key in [code, name] {
                    assert_eq!(nearest(key), Some(want), "{key}");
                    assert!(*regions.entry(*key).or_insert(want) == want, "{key}");
                }
            }
        }
    }
}
