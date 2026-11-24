from pypdf import PdfReader

reader = PdfReader("policy.pdf")
print("Total pages", len(reader.pages))

first_page = reader.pages[0]
text = first_page.extract_text()

print("First 500 characters")
print(text[:500])