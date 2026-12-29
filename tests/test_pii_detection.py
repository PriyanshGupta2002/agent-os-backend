from modules.privacy.detector import PIIDetector, pii_detector


def detections(text):
    return [(item.entity_type, text[item.start:item.end], item.risk_level) for item in pii_detector.detect(text)]


def test_indian_phone_and_email_detection():
    text = "Call me on +91 98765 43210 or email priya.sharma@example.com."
    found = detections(text)
    assert any(item[0] == "PHONE_NUMBER" for item in found)
    assert any(item[0] == "EMAIL_ADDRESS" for item in found)
    assert any("98765 43210" in item[1] for item in found)


def test_hinglish_phone_and_name_detection():
    text = "मेरा फोन नंबर 9876543210 है और मेरा नाम Priyansh है."
    found = detections(text)
    assert any(item[0] == "PHONE_NUMBER" for item in found)
    assert any(item[0] == "PERSON" for item in found)


def test_pan_aadhaar_passport_and_voter_detection():
    text = (
        "PAN ABCPD1234E, Aadhaar 2345 6789 0123, "
        "passport A1234567, voter EPIC ABC1234567."
    )
    found = detections(text)
    entity_types = {item[0] for item in found}
    assert "PAN_NUMBER" in entity_types
    assert "AADHAAR_NUMBER" in entity_types
    assert "PASSPORT_NUMBER" in entity_types
    assert "VOTER_ID" in entity_types


def test_indian_passport_uses_indian_context():
    found = detections("My Indian passport number is A1234567.")
    assert any(item[0] == "INDIAN_PASSPORT_NUMBER" for item in found)


def test_driving_license_detection_requires_context():
    text = "Driving licence number: MH12 2019 0012345"
    found = detections(text)
    assert any(item[0] == "DRIVING_LICENSE_NUMBER" for item in found)
    assert not any(
        item[0] == "DRIVING_LICENSE_NUMBER"
        for item in detections("Reference MH12 2019 0012345")
    )


def test_upi_credit_card_bank_account_and_ifsc_detection():
    text = (
        "Pay via priyansh@okaxis using card 4111 1111 1111 1111; "
        "savings account number 123456789012 and IFSC HDFC0001234."
    )
    found = detections(text)
    entity_types = {item[0] for item in found}
    assert "UPI_ID" in entity_types
    assert "CREDIT_CARD" in entity_types
    assert "BANK_ACCOUNT_NUMBER" in entity_types
    assert "IFSC_CODE" in entity_types


def test_credit_card_requires_luhn_validation():
    assert any(
        item[0] == "CREDIT_CARD"
        for item in detections("Card 4111 1111 1111 1111")
    )
    assert not any(
        item[0] == "CREDIT_CARD"
        for item in detections("Card 4111 1111 1111 1112")
    )


def test_context_aware_false_positive_handling():
    # Arbitrary 10-12 digit values and version-like dotted numbers are not
    # classified as sensitive identifiers without validation/context.
    assert detections("Order reference 123456789012") == []
    assert detections("Service version 1.2.3.4.5") == []
    assert not any(
        item[0] == "PHONE_NUMBER"
        for item in detections("Invoice number 1234567890")
    )
    assert detections("PIN code 400001 in the document") == []


def test_aadhaar_checksum_and_context_handling():
    # Formatted/labelled synthetic Aadhaar is accepted even without checksum.
    assert any(
        item[0] == "AADHAAR_NUMBER"
        for item in detections("Aadhaar number: 2345 6789 0123")
    )
    # Unformatted arbitrary 12-digit number without context is rejected.
    assert not any(
        item[0] == "AADHAAR_NUMBER"
        for item in detections("Reference 234567890123")
    )


def test_additional_required_categories_and_secret_compatibility():
    text = (
        "DOB: 01/01/1990; home address: 123 Main Street, Mumbai; "
        "IP 192.168.1.10; email me at a@b.com; password is hunter2; "
        "token ghp_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    )
    found = detections(text)
    entity_types = {item[0] for item in found}
    assert "DATE_OF_BIRTH" in entity_types
    assert "HOME_ADDRESS" in entity_types
    assert "IP_ADDRESS" in entity_types
    assert "AUTH_SECRET" in entity_types
    assert "EMAIL_ADDRESS" in entity_types


def test_detection_result_shape_and_min_confidence():
    detector = PIIDetector(min_confidence=0.99)
    assert detector.detect("Email a@b.com") == []
    detections_ = pii_detector.detect("Aadhaar: 2345 6789 0123")
    assert detections_
    payload = detections_[0].to_dict()
    assert set(payload) == {
        "entity_type",
        "start",
        "end",
        "confidence",
        "risk_level",
        "recommended_action",
    }
    assert "2345 6789 0123" not in repr(payload)
