"""
Prompt Templates for Test Case Generation
Various templates optimized for different testing scenarios
"""

TEMPLATES = {
    "api_testing": """@workspace Generate API test cases based on our documentation.

**Context from test documentation:**
{context}

**Requirements:**
{user_query}

Generate comprehensive API test cases including:
- Endpoint validation
- Request/Response verification
- Authentication tests
- Error handling scenarios
- Rate limiting tests
- Data validation tests

Format each test case with: ID, Description, Method, Endpoint, Headers, Body, Expected Response, Status Code.""",

    "ui_testing": """@workspace Generate UI/E2E test cases based on our documentation.

**Context from test documentation:**
{context}

**Requirements:**
{user_query}

Generate comprehensive UI test cases including:
- User flow validation
- Form validation tests
- Navigation tests
- Responsive design tests
- Accessibility checks
- Cross-browser scenarios

Format each test case with: ID, Description, Preconditions, Steps, Expected Results, Screenshots needed.""",

    "unit_testing": """@workspace Generate unit test cases based on our documentation.

**Context from test documentation:**
{context}

**Requirements:**
{user_query}

Generate comprehensive unit test cases including:
- Happy path scenarios
- Edge cases and boundary conditions
- Null/empty input handling
- Error throwing scenarios
- Mock dependencies
- Code coverage considerations

Format each test with: Test name, Arrange, Act, Assert, Test data.""",

    "security_testing": """@workspace Generate security test cases based on our documentation.

**Context from test documentation:**
{context}

**Requirements:**
{user_query}

Generate security-focused test cases including:
- Authentication bypass attempts
- Authorization checks
- Input validation (SQL injection, XSS)
- Session management
- Data exposure risks
- OWASP Top 10 considerations

Format each test case with: ID, Threat Category, Test Description, Attack Vector, Expected Behavior, Severity.""",

    "performance_testing": """@workspace Generate performance test cases based on our documentation.

**Context from test documentation:**
{context}

**Requirements:**
{user_query}

Generate performance test cases including:
- Load testing scenarios
- Stress testing scenarios
- Endurance testing
- Spike testing
- Scalability testing
- Response time benchmarks

Format each test case with: ID, Test Type, User Load, Duration, Success Criteria, Metrics to Capture.""",

    "database_testing": """@workspace Generate database test cases based on our documentation.

**Context from test documentation:**
{context}

**Requirements:**
{user_query}

Generate database test cases including:
- CRUD operation validation
- Data integrity checks
- Constraint validation
- Transaction handling
- Stored procedure tests
- Migration/rollback tests

Format each test case with: ID, Operation, Table(s), Test Data, Expected Result, Rollback Steps.""",

    "integration_testing": """@workspace Generate integration test cases based on our documentation.

**Context from test documentation:**
{context}

**Requirements:**
{user_query}

Generate integration test cases including:
- Service-to-service communication
- API contract validation
- Data flow verification
- Error propagation
- Timeout handling
- Circuit breaker scenarios

Format each test case with: ID, Components Involved, Test Flow, Mocks Needed, Expected Behavior, Failure Scenarios.""",

    "regression_testing": """@workspace Generate regression test cases based on our documentation.

**Context from test documentation:**
{context}

**Requirements:**
{user_query}

Generate regression test cases focusing on:
- Core functionality verification
- Bug fix validation
- Feature interaction tests
- Backward compatibility
- Configuration changes impact
- Data migration verification

Format each test case with: ID, Priority, Feature Area, Test Description, Steps, Expected vs Actual, Related Bug IDs."""
}


def get_template(template_name: str) -> str:
    """Get a specific prompt template"""
    return TEMPLATES.get(template_name, TEMPLATES["api_testing"])


def list_templates() -> list:
    """List all available template names"""
    return list(TEMPLATES.keys())


def get_all_templates() -> dict:
    """Get all templates"""
    return TEMPLATES.copy()
