async function changePassword(){

    const oldPassword =
        document.getElementById(
            "old-password"
        ).value;

    const newPassword =
        document.getElementById(
            "new-password"
        ).value;

    const confirmPassword =
        document.getElementById(
            "confirm-password"
        ).value;

    if(oldPassword === ""){

        alert("Please enter current password.");

        return;

    }

    if(newPassword === ""){

        alert("Please enter new password.");

        return;

    }

    if(newPassword !== confirmPassword){

        alert("Passwords do not match.");

        return;

    }

    const response =
        await fetch(
            "/api/admin/password",
            {
                method:"PUT",
                headers:{
                    "Content-Type":"application/json"
                },
                body:JSON.stringify({
                    old_password: oldPassword,
                    new_password: newPassword
                })
            }
        );

    const result =
        await response.json();

    if(result.success){

        alert("Password changed successfully.");

        document.getElementById("old-password").value = "";
        document.getElementById("new-password").value = "";
        document.getElementById("confirm-password").value = "";

    }else{

        alert(result.message);

    }

}

