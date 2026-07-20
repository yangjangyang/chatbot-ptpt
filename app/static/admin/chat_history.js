let chatData = [];

async function loadChatHistory(){

    const response =
        await fetch("/api/chat-history");

    chatData =
        await response.json();

    renderChats(chatData);

}

function renderChats(data){

    const list =
        document.getElementById("chat-list");

    list.innerHTML = "";
    if(data.length === 0){

    list.innerHTML = `
        <h3>No chat history found.</h3>
    `;

    return;

}

    data.forEach(item=>{

        list.innerHTML += `

        <div class="knowledge-card">

            <h3>${item.message_time}</h3>

            <p><b>👤 User</b></p>

            <pre>${item.user_message}</pre>

            <p><b>🤖 Bot</b></p>

            <pre>${item.bot_reply}</pre>

            <br>

            <button onclick="deleteChat(${item.id})">
                🗑 Delete
            </button>

        </div>

        <br>

        `;

    });

}

function searchChat(){

    const keyword =
        document
        .getElementById("search-box")
        .value
        .toLowerCase();

    const filtered =
        chatData.filter(item=>

            item.user_message
                .toLowerCase()
                .includes(keyword)

            ||

            item.bot_reply
                .toLowerCase()
                .includes(keyword)

        );

    renderChats(filtered);

}

async function deleteChat(id){

    const ok =
        confirm("Delete this chat history?");

    if(!ok){

        return;

    }

    const response =
        await fetch(

            `/api/chat-history/${id}`,

            {
                method:"DELETE"
            }

        );

    const result =
        await response.json();

    if(result.success){

        loadChatHistory();

    }

}

loadChatHistory();

async function deleteAllChats(){

    const ok = confirm(
        "Delete ALL chat history?"
    );

    if(!ok){

        return;

    }

    const response =
        await fetch(
            "/api/chat-history",
            {
                method: "DELETE"
            }
        );

    const result =
        await response.json();

    if(result.success){

        alert(
            "All chat history deleted."
        );

        loadChatHistory();

    }

}