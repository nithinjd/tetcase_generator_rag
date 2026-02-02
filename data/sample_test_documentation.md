# Sample Test Case Documentation

This is a sample test documentation file. Place your actual test documentation PDFs in the `data/pdfs` directory.

## Example Test Cases

### TC001: User Login - Valid Credentials

**Objective:** Verify that users can successfully log in with valid credentials

**Preconditions:**
- User account exists in the system
- User is on the login page

**Test Steps:**
1. Navigate to the login page
2. Enter valid email address
3. Enter valid password
4. Click the "Login" button

**Expected Results:**
- User is redirected to the dashboard
- Welcome message is displayed
- User session is created

**Priority:** High

---

### TC002: User Login - Invalid Password

**Objective:** Verify that login fails with invalid password

**Preconditions:**
- User account exists in the system
- User is on the login page

**Test Steps:**
1. Navigate to the login page
2. Enter valid email address
3. Enter invalid password
4. Click the "Login" button

**Expected Results:**
- Error message "Invalid credentials" is displayed
- User remains on the login page
- Failed attempt is logged

**Priority:** High

---

### TC003: User Registration - New Account

**Objective:** Verify that new users can create an account

**Preconditions:**
- User is on the registration page
- Email address is not already registered

**Test Steps:**
1. Navigate to registration page
2. Enter valid email address
3. Enter password meeting requirements
4. Confirm password
5. Accept terms and conditions
6. Click "Create Account"

**Expected Results:**
- Success message is displayed
- Verification email is sent
- User record is created in database

**Priority:** High

---

## API Test Cases

### API-TC001: GET /users - List All Users

**Endpoint:** GET /api/v1/users
**Authentication:** Bearer token required

**Test Steps:**
1. Send GET request to /api/v1/users
2. Include valid Authorization header

**Expected Response:**
```json
{
  "status": "success",
  "data": [
    {"id": 1, "email": "user@example.com", "name": "Test User"}
  ],
  "total": 1
}
```

**Status Code:** 200 OK

---

### API-TC002: POST /users - Create User

**Endpoint:** POST /api/v1/users
**Authentication:** Admin token required

**Request Body:**
```json
{
  "email": "newuser@example.com",
  "password": "SecurePass123!",
  "name": "New User"
}
```

**Expected Response:**
```json
{
  "status": "success",
  "data": {
    "id": 2,
    "email": "newuser@example.com",
    "name": "New User"
  }
}
```

**Status Code:** 201 Created

---

## Best Practices for Test Cases

1. **Clear Objectives:** Each test case should have a single, clear objective
2. **Reproducible Steps:** Steps should be detailed enough for anyone to follow
3. **Expected Results:** Clearly define what success looks like
4. **Test Data:** Include specific test data when relevant
5. **Priority:** Assign priority based on business impact
6. **Traceability:** Link test cases to requirements
