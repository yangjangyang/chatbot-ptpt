let knowledgeData = [];

let editingId = null;

let currentPage = 1;

const itemsPerPage = 10;

async function loadDashboard() {

    // Dashboard
    const dashboard = await fetch("/api/dashboard");
    const stats = await dashboard.json();

    document.getElementById("visitor-count").innerText = stats.visitors;
    document.getElementById("message-count").innerText = stats.messages;
    document.getElementById("unknown-count").innerText = stats.unknown;

    // Knowledge
    const response = await fetch("/api/knowledge");
    const knowledge = await response.json();
    
    knowledgeData = knowledge;

    document.getElementById("knowledge-count").innerText = knowledge.length;

    const list = document.getElementById("knowledge-list");

    list.innerHTML = "";

    renderKnowledge();

}

loadDashboard();

function searchKnowledge(){

    const keyword = document
        .getElementById("search-box")
        .value
        .toLowerCase();

    if(keyword === ""){

        renderKnowledge();

        return;

    }

    const filtered = knowledgeData.filter(item =>

        item.content
            .toLowerCase()
            .includes(keyword)

    );

    const list =
        document.getElementById("knowledge-list");

    list.innerHTML = "";

    filtered.forEach(item => {

        list.innerHTML += `
            <div class="knowledge-card">

                <h3>Knowledge #${item.id}</h3>

                <pre>${item.content}</pre>

                <button onclick="editKnowledgeById(${item.id})">
                    ✏️ Edit
                </button>

                <button onclick="deleteKnowledge(${item.id})">
                    🗑️ Delete
                </button>

            </div>

            <br>
        `;

    });

}

function renderKnowledge() {

    const list = document.getElementById("knowledge-list");

    list.innerHTML = "";

    const start = (currentPage - 1) * itemsPerPage;

    const end = start + itemsPerPage;

    const pageData = knowledgeData.slice(start, end);

    pageData.forEach((item, index) => {

        list.innerHTML += `
            <div class="knowledge-card">

                <h3>Knowledge #${start + index + 1}</h3>

                <pre>${item.content}</pre>

                <button onclick="editKnowledge(${start + index})">
                    ✏️ Edit
                </button>

                <button onclick="deleteKnowledge(${item.id})">
                    🗑️ Delete
                </button>

            </div>

            <br>
        `;

    });

    document.getElementById("page-number").innerText =
        `Page ${currentPage}`;

}

function nextPage(){

    if(currentPage * itemsPerPage < knowledgeData.length){

        currentPage++;

        renderKnowledge();

    }

}

function previousPage(){

    if(currentPage > 1){

        currentPage--;

        renderKnowledge();

    }

}
async function addKnowledge() {

    const content = document.getElementById("new-knowledge").value;

    if (content.trim() === "") {
        alert("Please enter knowledge.");
        return;
    }

    let url = "/api/knowledge/add";
    let method = "POST";

    if (editingId !== null) {
        url = `/api/knowledge/${editingId}`;
        method = "PUT";
    }

    const response = await fetch(url, {
        method: method,
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify({
            content: content
        })
    });

    const result = await response.json();

    if (result.success) {

        alert(
            editingId === null
                ? "Knowledge added successfully!"
                : "Knowledge updated successfully!"
        );

        document.getElementById("new-knowledge").value = "";

        editingId = null;

        document.getElementById("save-button").innerText =
            "➕ Save Knowledge";

        await loadDashboard();
    }
}

function editKnowledge(index){

    const item = knowledgeData[index];

    if(!item){
        return;
    }

    editingId = item.id;

    document.getElementById("save-button").innerText =
        "💾 Update Knowledge";

    document.getElementById("new-knowledge").value =
        item.content;

    window.scrollTo({
        top:0,
        behavior:"smooth"
    });

}
function editKnowledgeById(id){

    const item = knowledgeData.find(
        k => k.id === id
    );

    if(!item){
        return;
    }

    editingId = item.id;

    document.getElementById("save-button").innerText =
        "💾 Update Knowledge";

    document.getElementById("new-knowledge").value =
        item.content;

    window.scrollTo({
        top:0,
        behavior:"smooth"
    });

}

async function deleteKnowledge(id){

    const ok = confirm(
        "Are you sure you want to delete this knowledge?"
    );

    if(!ok){
        return;
    }

    const response = await fetch(
        `/api/knowledge/${id}`,
        {
            method: "DELETE"
        }
    );

    const result = await response.json();

    if(result.success){

        alert("Knowledge deleted successfully!");

        await loadDashboard();

    }else{

        alert("Delete failed.");

    }

}

async function exportKnowledge(){

    const response = await fetch(
        "/api/knowledge/export",
        {
            method: "POST"
        }
    );

    const result = await response.json();

    if(result.success){

        alert("knowledge.txt exported successfully!");

    }else{

        alert("Export failed.");

    }

}
async function importKnowledge(){

    const ok = confirm(
        "Import knowledge.txt into database?"
    );

    if(!ok){
        return;
    }

    const response = await fetch(
        "/api/knowledge/import",
        {
            method: "POST"
        }
    );

    const result = await response.json();

    if(result.success){

        alert(
            "Knowledge imported successfully!"
        );

        await loadDashboard();

    }else{

        alert(
            "Import failed."
        );

    }

}