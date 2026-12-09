using System;
using System.Collections.Generic;
using System.Threading.Tasks;

namespace RefactoringExample;

public static class Program
{
    private static readonly ApplicationServices Services = new();

    public static void Main(string[] args)
    {
        Console.WriteLine("=== Starting Application ===\n");
        InitApp();
        RunTests();
        Console.WriteLine("\n=== Application Completed ===");
    }

    public static void InitApp()
    {
        Console.WriteLine("Initializing application...");
        SetupMiddleware();
        Console.WriteLine("Application started!");
    }

    public static void SetupMiddleware() => Services.Middleware.InitializeAsync().GetAwaiter().GetResult();

    public static bool ValidateUser(Dictionary<string, object> userData) => Services.Validator.Validate(userData);

    public static bool IsValidEmail(string email) => Services.Validator.IsValidEmail(email);

    public static bool ChkUsrInpt(string val) => Services.Validator.IsValidUserInput(val);

    public static Task<AuthResult> CheckAuth(string username) => Services.Authentication.CheckAuthAsync(username);

    public static Task<UserData> GetUserData(int userId) => Services.Authentication.GetUserDataAsync(userId);

    public static Task<PermissionResult> GetPermissions(string role) => Services.Authentication.GetPermissionsAsync(role);

    public static void ProcessUserRegistration(Dictionary<string, object> userData) =>
        Services.Registration.Register(userData);

    public static void SendWelcomeEmail(string email) => Services.Notifications.SendWelcomeEmail(email);

    public static void RunTests()
    {
        Console.WriteLine("\n=== Running Tests ===\n");
        Console.WriteLine("Testing user input validation:");
        Console.WriteLine($"Result for 'abc': {ChkUsrInpt("abc")}");
        Console.WriteLine($"Result for 'a': {ChkUsrInpt("a")}");

        Console.WriteLine("\nTesting email validation:");
        Console.WriteLine($"Result for 'test@example.com': {IsValidEmail("test@example.com")}");
        Console.WriteLine($"Result for 'invalid-email': {IsValidEmail("invalid-email")}");

        Console.WriteLine("\nTesting user registration:");
        ProcessUserRegistration(new Dictionary<string, object>
        {
            ["username"] = "  JohnDoe  ", ["email"] = "john@example.com"
        });
        ProcessUserRegistration(new Dictionary<string, object>
        {
            ["username"] = "Alice", ["email"] = "invalid-email"
        });
        ProcessUserRegistration(new Dictionary<string, object>
        {
            ["username"] = "Bob", ["email"] = "bob@example.com"
        });
        Console.WriteLine("=== Tests Completed ===\n");
    }
}

public sealed class ApplicationServices
{
    public UserValidator Validator { get; } = new();
    public AuthenticationService Authentication { get; } = new();
    public MiddlewareInitializer Middleware { get; }
    public RegistrationService Registration { get; }
    public NotificationService Notifications { get; } = new();

    public ApplicationServices()
    {
        Middleware = new MiddlewareInitializer(Authentication);
        Registration = new RegistrationService(Validator, Notifications);
    }
}

public sealed class MiddlewareInitializer
{
    private readonly AuthenticationService authentication;

    public MiddlewareInitializer(AuthenticationService authentication) => this.authentication = authentication;

    public async Task InitializeAsync()
    {
        Console.WriteLine("Setting up middleware...");
        try
        {
            Console.WriteLine("Checking authentication...");
            var authResult = await authentication.CheckAuthAsync("user123");
            if (!authResult.IsAuthenticated)
            {
                Console.WriteLine("Authentication failed - access denied");
                Console.WriteLine("Middleware setup completed");
                return;
            }

            Console.WriteLine($"User {authResult.UserId} authenticated successfully");
            Console.WriteLine("Fetching user data...");
            var userData = await authentication.GetUserDataAsync(authResult.UserId);
            if (!userData.IsValid)
            {
                Console.WriteLine("Invalid user data - cannot proceed");
                Console.WriteLine("Middleware setup completed");
                return;
            }

            Console.WriteLine($"User role: {userData.Role}");
            Console.WriteLine("Checking permissions...");
            var permissions = await authentication.GetPermissionsAsync(userData.Role);
            Console.WriteLine(permissions.CanAccess
                ? "Access granted to all resources"
                : "Access denied - insufficient permissions");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Error in middleware setup: {ex.Message}");
        }

        Console.WriteLine("Middleware setup completed");
    }
}

public sealed class UserValidator
{
    public bool Validate(Dictionary<string, object> userData)
    {
        // Preserve the original lookup order, exceptions and current-culture rules.
        Console.WriteLine($"Validating user: {userData["username"]}");
        if (!userData.ContainsKey("username") || string.IsNullOrEmpty(userData["username"].ToString()))
        {
            Console.WriteLine("Validation failed: username is required");
            return false;
        }

        var username = userData["username"].ToString()!.Trim().ToLower();
        userData["username"] = username;
        Console.WriteLine($"Sanitized username: {username}");
        if (!userData.ContainsKey("email") || !HasEmailMarker(userData["email"].ToString()!))
        {
            Console.WriteLine("Validation failed: invalid email format");
            return false;
        }

        if (!IsValidEmail(userData["email"].ToString()!))
        {
            Console.WriteLine("Validation failed: email is invalid");
            return false;
        }

        Console.WriteLine("User validation successful");
        return true;
    }

    public bool IsValidEmail(string email)
    {
        Console.WriteLine($"Validating email: {email}");
        return HasEmailMarker(email);
    }

    private static bool HasEmailMarker(string email) => email.Contains("@");

    public bool IsValidUserInput(string value)
    {
        Console.WriteLine($"Checking user input: {value}");
        return !string.IsNullOrEmpty(value) && value.Length > 2;
    }
}

public sealed class RegistrationService
{
    private readonly UserValidator validator;
    private readonly NotificationService notifications;

    public RegistrationService(UserValidator validator, NotificationService notifications)
    {
        this.validator = validator;
        this.notifications = notifications;
    }

    public void Register(Dictionary<string, object> userData)
    {
        Console.WriteLine("\n--- Processing User Registration ---");
        if (!validator.Validate(userData))
        {
            Console.WriteLine("User registration failed: validation error");
            return;
        }

        var user = UserRecord.From(userData);
        Console.WriteLine($"User {user.Username} created successfully");
        notifications.SendWelcomeEmail(user.Email.ToString()!);
        Console.WriteLine("--- User Registration Completed ---\n");
    }
}

public sealed class NotificationService
{
    public void SendWelcomeEmail(string email) => Console.WriteLine($"Sending welcome email to {email}");
}

public sealed class AuthenticationService
{
    public async Task<AuthResult> CheckAuthAsync(string username)
    {
        Console.WriteLine($"Authenticating user: {username}");
        await Task.Delay(100);
        return new AuthResult { IsAuthenticated = true, UserId = 123 };
    }

    public async Task<UserData> GetUserDataAsync(int userId)
    {
        Console.WriteLine($"Fetching data for user ID: {userId}");
        await Task.Delay(100);
        return new UserData { IsValid = true, Role = "admin" };
    }

    public async Task<PermissionResult> GetPermissionsAsync(string role)
    {
        Console.WriteLine($"Checking permissions for role: {role}");
        await Task.Delay(100);
        return new PermissionResult { CanAccess = true };
    }
}

public sealed record UserRecord(object Username, object Email, DateTime CreatedAt)
{
    public static UserRecord From(Dictionary<string, object> data) =>
        new(data["username"], data["email"], DateTime.Now);
}

public sealed class AuthResult { public bool IsAuthenticated { get; set; } public int UserId { get; set; } }
public sealed class UserData { public bool IsValid { get; set; } public string Role { get; set; } = string.Empty; }
public sealed class PermissionResult { public bool CanAccess { get; set; } }


